"""Private CPU inventory checksum verification; no parquet reads."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
import urllib.parse
from r13g_private_cpu_controller import config, cli, state, require
from kaggle_status import ACTIVE

RUNNER = '''
import hashlib
import json
from pathlib import Path

def verify(root, expected):
    paths = list(root.rglob("R13E_PRIVATE_METADATA_INVENTORY.json"))
    if len(paths) != 1 or not paths[0].is_file():
        raise ValueError("INVENTORY_MISSING_OR_AMBIGUOUS")
    digest = hashlib.sha256()
    with paths[0].open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("INVENTORY_HASH_MISMATCH")
    return {"status": "INVENTORY_HASH_PASS", "inventory_sha256": expected,
            "parquet_opened": False, "gpu_requested": False}
'''

def notify(message):
    try:
        data = urllib.parse.urlencode({"chat_id": os.environ["TELEGRAM_CHAT_ID"],
            "text": "MASTER 01F-R19B | " + message}).encode()
        url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"] + "/sendMessage"
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as response:
            require(json.load(response).get("ok") is True)
    except Exception:
        print("R19B_TELEGRAM_UNCONFIRMED", flush=True)

def package(path, c, kernel):
    code = RUNNER + "\ntry:\n    receipt = verify(Path('/kaggle/input'), " + repr(c["inventory_sha256"]) + ")\n    receipt.update(run_id=" + repr(c["run_id"]) + ", source_commit=" + repr(c["source_commit"]) + ")\n    Path('/kaggle/working/R19B_RECEIPT.json').write_text(json.dumps(receipt))\nexcept Exception:\n    raise RuntimeError('R19B_PRIVATE_CHECK_FAILED') from None\n"
    compile(code, "runner.py", "exec")
    (path / "runner.py").write_text(code)
    meta = {"id": kernel, "title": kernel.split("/")[1], "code_file": "runner.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [c["dataset_source"]], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    (path / "kernel-metadata.json").write_text(json.dumps(meta))

def validate_receipt(path, c):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 4096)
    require(json.loads(path.read_text()) == {"status": "INVENTORY_HASH_PASS",
        "inventory_sha256": c["inventory_sha256"], "run_id": c["run_id"],
        "source_commit": c["source_commit"], "parquet_opened": False,
        "gpu_requested": False})

def main():
    require(os.environ.get("GITHUB_RUN_ATTEMPT") == "1")
    c = config()
    c.update(run_id=os.environ["GITHUB_RUN_ID"], source_commit=os.environ["GITHUB_SHA"])
    kernel = c["dataset_source"].split("/")[0] + "/master-01f-r19b-private-inventory"
    require(state(kernel) == "missing")
    notify("controller started")
    with tempfile.TemporaryDirectory() as tmp:
        package(Path(tmp), c, kernel)
        cli("kernels", "push", "-p", tmp)
    notify("submission accepted")
    start = time.monotonic()
    running = False
    while time.monotonic() - start < 1800:
        s = state(kernel)
        if s == "running" and not running:
            notify("Kaggle runtime RUNNING observed")
            running = True
        if s == "complete":
            with tempfile.TemporaryDirectory() as tmp:
                cli("kernels", "output", kernel, "-p", tmp, "--file-pattern", "^R19B_RECEIPT[.]json$")
                validate_receipt(Path(tmp) / "R19B_RECEIPT.json", c)
            print("R19B_INVENTORY_HASH_PASS", flush=True)
            notify("COMPLETE | inventory checksum verified | no parquet read")
            return
        require(s in ACTIVE or (s == "missing" and time.monotonic() - start < 120))
        time.sleep(30)
    raise ValueError("R19B_MONITOR_TIMEOUT")

def selftest():
    ns = {}
    exec(RUNNER, ns)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        f = p / "R13E_PRIVATE_METADATA_INVENTORY.json"
        f.write_bytes(b"synthetic")
        expected = hashlib.sha256(b"synthetic").hexdigest()
        (p / "train-00000-of-00001.parquet").write_bytes(b"not parquet")
        require(ns["verify"](p, expected)["status"] == "INVENTORY_HASH_PASS")
        for root, digest in [(p, "0"*64), (p/"missing", expected)]:
            try:
                ns["verify"](root, digest)
            except ValueError:
                pass
            else:
                raise AssertionError("expected rejection")
        d = p/"duplicate"
        d.mkdir()
        (d/f.name).write_bytes(b"synthetic")
        try:
            ns["verify"](p, expected)
        except ValueError:
            pass
        else:
            raise AssertionError("expected duplicate rejection")
        c = {"inventory_sha256": expected, "dataset_source":"owner/example",
             "run_id":"1", "source_commit":"a"*40}
        package(p, c, "owner/example-kernel")
        m = json.loads((p/"kernel-metadata.json").read_text())
        require(m["is_private"] and not m["enable_gpu"] and not m["enable_tpu"] and not m["enable_internet"])
        receipt = {"status":"INVENTORY_HASH_PASS","inventory_sha256":expected,
            "run_id":"1","source_commit":"a"*40,"parquet_opened":False,"gpu_requested":False}
        rp=p/"receipt.json"
        rp.write_text(json.dumps(receipt))
        validate_receipt(rp,c)
        receipt["parquet_opened"]=True
        rp.write_text(json.dumps(receipt))
        try:
            validate_receipt(rp,c)
        except ValueError:
            pass
        else:
            raise AssertionError("expected invalid receipt rejection")
    print("R19B_SYNTHETIC_TESTS_PASS")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        selftest()
    elif not sys.argv[1:]:
        try:
            main()
        except Exception:
            notify("blocked or status uncertain | no automatic retry")
            raise SystemExit("R19B_BLOCKED_NO_RETRY") from None
    else:
        raise SystemExit("invalid arguments")
