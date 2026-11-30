"""Private CPU exact PMCID overlap only; no labels or article text."""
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
import re
from pathlib import Path

def pmcid(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError("INVALID_PMCID")
    match = re.fullmatch(r"(?:PMC)?([1-9][0-9]*)", str(value).strip(), re.I)
    if not match:
        raise ValueError("INVALID_PMCID")
    return match.group(1)

def verify(root, expected, training):
    paths = list(root.rglob("R13E_PRIVATE_METADATA_INVENTORY.json"))
    if len(paths) != 1 or not paths[0].is_file():
        raise ValueError("INVENTORY_MISSING_OR_AMBIGUOUS")
    raw = paths[0].read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("INVENTORY_HASH_MISMATCH")
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("INVALID_INVENTORY")
    historical = {pmcid(row["pmcid"]) for row in rows}
    external = {pmcid(x) for x in training}
    if len(historical) != len(rows) or len(external) != len(training) or not external:
        raise ValueError("DUPLICATE_OR_EMPTY_IDS")
    overlap = len(historical & external)
    return {"status":"EXACT_PMCID_AUDIT_COMPLETE", "inventory_sha256":expected,
            "historical_articles":len(historical), "external_articles":len(external),
            "exact_overlap":overlap, "external_not_exact_matched":len(external)-overlap,
            "study_family_independence_established":False, "license_clearance_established":False,
            "parquet_opened":False, "gpu_requested":False}
'''

MANIFEST_URL = "https://raw.githubusercontent.com/jayded/evidence-inference/b9831b6c59b52ac2d277f757d413ececf0949a8d/annotations/splits/train_article_ids.txt"
MANIFEST_BLOB = "5c34f22c5bfb7d802fe9052aa77f199c539a65b1"
MANIFEST_COUNT = 3562

def parse_manifest(raw, expected_blob=MANIFEST_BLOB, expected_count=MANIFEST_COUNT):
    require(hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\\0" + raw).hexdigest() == expected_blob)
    ids = raw.decode("utf-8").split()
    require(len(ids) == expected_count == len(set(ids)))
    require(all(x.isascii() and x.isdecimal() and x[0] != "0" for x in ids))
    return ids

def fetch_manifest():
    with urllib.request.urlopen(MANIFEST_URL, timeout=30) as response:
        require(response.geturl() == MANIFEST_URL)
        raw = response.read(65537)
    require(len(raw) <= 65536)
    return parse_manifest(raw)


def notify(message):
    try:
        data = urllib.parse.urlencode({"chat_id": os.environ["TELEGRAM_CHAT_ID"],
            "text": "MASTER 01F-R22 | " + message}).encode()
        url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"] + "/sendMessage"
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as response:
            require(json.load(response).get("ok") is True)
    except Exception:
        print("R22_TELEGRAM_UNCONFIRMED", flush=True)

def package(path, c, kernel):
    code = RUNNER + "\ntry:\n    receipt = verify(Path('/kaggle/input'), " + repr(c["inventory_sha256"]) + ", " + repr(c["training"]) + ")\n    receipt.update(run_id=" + repr(c["run_id"]) + ", source_commit=" + repr(c["source_commit"]) + ")\n    Path('/kaggle/working/R22_RECEIPT.json').write_text(json.dumps(receipt))\nexcept Exception:\n    raise RuntimeError('R22_PRIVATE_CHECK_FAILED') from None\n"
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
    receipt = json.loads(path.read_text())
    fixed = {"status":"EXACT_PMCID_AUDIT_COMPLETE","inventory_sha256":c["inventory_sha256"],
             "run_id":c["run_id"],"source_commit":c["source_commit"],
             "external_articles":len(c["training"]), "study_family_independence_established":False,
             "license_clearance_established":False,"parquet_opened":False,"gpu_requested":False}
    require(set(receipt) == set(fixed) | {"historical_articles","exact_overlap","external_not_exact_matched"})
    require(all(receipt[k] == v for k,v in fixed.items()))
    h,o,n = (receipt[k] for k in ("historical_articles","exact_overlap","external_not_exact_matched"))
    require(all(type(x) is int for x in (h,o,n)) and h>0 and 0<=o<=min(h,len(c["training"])) and n==len(c["training"])-o)

def main():
    require(os.environ.get("GITHUB_RUN_ATTEMPT") == "1")
    c = config()
    c["training"] = fetch_manifest()
    c.update(run_id=os.environ["GITHUB_RUN_ID"], source_commit=os.environ["GITHUB_SHA"])
    kernel = c["dataset_source"].split("/")[0] + "/master-01f-r22-private-overlap"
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
                cli("kernels", "output", kernel, "-p", tmp, "--file-pattern", "^R22_RECEIPT[.]json$")
                validate_receipt(Path(tmp) / "R22_RECEIPT.json", c)
            print("R22_EXACT_PMCID_AUDIT_PASS", flush=True)
            notify("COMPLETE | exact PMCID audit verified | independence pending")
            return
        require(s in ACTIVE or (s == "missing" and time.monotonic() - start < 120))
        time.sleep(30)
    raise ValueError("R22_MONITOR_TIMEOUT")

def selftest():
    ns = {}
    exec(RUNNER, ns)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        f = p / "R13E_PRIVATE_METADATA_INVENTORY.json"
        raw = json.dumps([{"pmcid":"PMC123"},{"pmcid":456}]).encode()
        f.write_bytes(raw)
        expected = hashlib.sha256(raw).hexdigest()
        training = ["123","789"]
        sample = b"123\\n789\\n"
        blob = hashlib.sha1(b"blob " + str(len(sample)).encode() + b"\\0" + sample).hexdigest()
        require(parse_manifest(sample, blob, 2) == training)
        (p/"train-00000-of-00001.parquet").write_bytes(b"never read")
        receipt = ns["verify"](p, expected, training)
        require(receipt["exact_overlap"] == 1 and receipt["external_not_exact_matched"] == 1)
        for root,digest,ids in [(p,"0"*64,training),(p/"missing",expected,training),(p,expected,["123","PMC123"]),(p,expected,["invalid"])]:
            try:
                ns["verify"](root,digest,ids)
            except ValueError:
                pass
            else:
                raise AssertionError("expected rejection")
        c = {"inventory_sha256":expected,"training":training,"dataset_source":"owner/example","run_id":"1","source_commit":"a"*40}
        package(p,c,"owner/example-kernel")
        m=json.loads((p/"kernel-metadata.json").read_text())
        require(m["is_private"] and not m["enable_gpu"] and not m["enable_tpu"] and not m["enable_internet"])
        receipt.update(run_id="1",source_commit="a"*40)
        rp=p/"receipt.json"
        rp.write_text(json.dumps(receipt))
        validate_receipt(rp,c)
        receipt["exact_overlap"]=2
        rp.write_text(json.dumps(receipt))
        try:
            validate_receipt(rp,c)
        except ValueError:
            pass
        else:
            raise AssertionError("expected invalid receipt rejection")
    print("R22_SYNTHETIC_TESTS_PASS")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        selftest()
    elif not sys.argv[1:]:
        try:
            main()
        except Exception:
            notify("blocked or status uncertain | no automatic retry")
            raise SystemExit("R22_BLOCKED_NO_RETRY") from None
    else:
        raise SystemExit("invalid arguments")
