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

from r24_metadata import OFFLINE as RUNNER, collect
import base64
import zlib

MANIFEST_URL = "https://raw.githubusercontent.com/jayded/evidence-inference/b9831b6c59b52ac2d277f757d413ececf0949a8d/annotations/splits/train_article_ids.txt"
MANIFEST_BLOB = "5c34f22c5bfb7d802fe9052aa77f199c539a65b1"
MANIFEST_COUNT = 3562

def parse_manifest(raw, expected_blob=MANIFEST_BLOB, expected_count=MANIFEST_COUNT):
    require(hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == expected_blob)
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
            "text": "MASTER 01F-R24 | " + message}).encode()
        url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"] + "/sendMessage"
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as response:
            require(json.load(response).get("ok") is True)
    except Exception:
        print("R24_TELEGRAM_UNCONFIRMED", flush=True)

def package(path, c, kernel):
    payload = base64.b64encode(zlib.compress(json.dumps(c["public"],sort_keys=True,separators=(",",":")).encode(),9)).decode()
    require(len(payload) <= 1500000)
    code = RUNNER + "\nimport base64,zlib\ntry:\n    raw=zlib.decompress(base64.b64decode(" + repr(payload) + "))\n    if hashlib.sha256(raw).hexdigest() != " + repr(c["public_metadata_sha256"]) + ":\n        raise ValueError('PUBLIC_METADATA_HASH_MISMATCH')\n    public=json.loads(raw)\n    receipt=screen(Path('/kaggle/input'), " + repr(c["inventory_sha256"]) + ", public)\n    receipt.update(run_id=" + repr(c["run_id"]) + ", source_commit=" + repr(c["source_commit"]) + ", public_metadata_sha256=" + repr(c["public_metadata_sha256"]) + ")\n    Path('/kaggle/working/R24_RECEIPT.json').write_text(json.dumps(receipt))\nexcept Exception:\n    raise RuntimeError('R24_PRIVATE_CHECK_FAILED') from None\n"
    compile(code, "runner.py", "exec")
    (path / "runner.py").write_text(code)
    meta = {"id": kernel, "title": kernel.split("/")[1], "code_file": "runner.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [c["dataset_source"]], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    (path / "kernel-metadata.json").write_text(json.dumps(meta))

def validate_receipt(path,c):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<8192)
    a=json.loads(path.read_text())
    fixed={"status":"PRELIMINARY_METADATA_SCREEN_COMPLETE","inventory_sha256":c["inventory_sha256"],"run_id":c["run_id"],"source_commit":c["source_commit"],"public_metadata_sha256":c["public_metadata_sha256"],"external_articles":len(c["public"]),"study_family_independence_established":False,"final_license_clearance_established":False,"parquet_opened":False,"gpu_requested":False}
    require(all(a.get(k)==v for k,v in fixed.items()))
    h,o,n=(a[k] for k in ("historical_articles","exact_overlap","candidate_articles"))
    require(all(type(x) is int for x in (h,o,n)) and h>0 and 0<=o<=min(h,len(c["public"])) and n==len(c["public"])-o)
    counts=a["counts"]
    require(set(counts)<={"unresolved","not_distributed","multiple_distributed_versions","retracted_or_unknown","license_or_type_not_cleared","identifier_missing","cross_identifier_or_title_trial_match","preliminary_metadata_pass"})
    require(all(type(x) is int and x>=0 for x in counts.values()) and sum(counts.values())==n)
    for k in ("historical_doi_available","historical_pmid_available","historical_title_digest_available"):
        require(type(a[k]) is int and 0<=a[k]<=h)
    require(set(a)==set(fixed)|{"historical_articles","exact_overlap","candidate_articles","counts","historical_doi_available","historical_pmid_available","historical_title_digest_available"})

def main():
    require(os.environ.get("GITHUB_RUN_ATTEMPT") == "1")
    c = config()
    c["training"] = fetch_manifest()
    notify("public metadata prefetch started")
    c["public"] = collect(c["training"])
    require(set(c["public"]) == set(c["training"]))
    require(any(v["state"]=="metadata" for v in c["public"].values()))
    c["public_metadata_sha256"] = hashlib.sha256(json.dumps(c["public"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    c.update(run_id=os.environ["GITHUB_RUN_ID"], source_commit=os.environ["GITHUB_SHA"])
    kernel = c["dataset_source"].split("/")[0] + "/master-01f-r24-private-metadata"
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
                cli("kernels", "output", kernel, "-p", tmp, "--file-pattern", "^R24_RECEIPT[.]json$")
                validate_receipt(Path(tmp) / "R24_RECEIPT.json", c)
            print("R24_PRELIMINARY_METADATA_SCREEN_PASS", flush=True)
            notify("COMPLETE | preliminary metadata screen verified | final clearance pending")
            return
        require(s in ACTIVE or (s == "missing" and time.monotonic() - start < 120))
        time.sleep(30)
    raise ValueError("R24_MONITOR_TIMEOUT")

def selftest():
    ns={}
    exec(RUNNER,ns)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        raw=json.dumps([{"pmcid":"PMC1","doi":"10.1234/old","pmid":"11","title_sha256":"a"*64,"title_trial_ids":["NCT12345678"]}]).encode()
        (p/"R13E_PRIVATE_METADATA_INVENTORY.json").write_bytes(raw)
        digest=hashlib.sha256(raw).hexdigest()
        good={"state":"metadata","doi":"10.1234/new","pmid":"22","title":"New study","is_retracted":False,"is_pmc_openaccess":True,"is_manuscript":False,"license_code":"CC BY"}
        public={"1":good,"2":good,"3":dict(good,doi="10.1234/OLD"),"4":dict(good,title="Follow-up NCT12345678"),"5":dict(good,is_retracted=True),"6":{"state":"unresolved"},"7":dict(good,license_code="CC BY-NC")}
        a=ns["screen"](p,digest,public)
        require(a["counts"]=={"preliminary_metadata_pass":1,"cross_identifier_or_title_trial_match":2,"retracted_or_unknown":1,"unresolved":1,"license_or_type_not_cleared":1})
        c={"inventory_sha256":digest,"public":public,"public_metadata_sha256":hashlib.sha256(json.dumps(public,sort_keys=True,separators=(",",":")).encode()).hexdigest(),"run_id":"1","source_commit":"a"*40,"dataset_source":"owner/example"}
        package(p,c,"owner/example")
        a.update(run_id="1",source_commit="a"*40,public_metadata_sha256=c["public_metadata_sha256"])
        rp=p/"receipt.json";rp.write_text(json.dumps(a));validate_receipt(rp,c)
        a["counts"]["preliminary_metadata_pass"]=10
        rp.write_text(json.dumps(a))
        try:
            validate_receipt(rp,c)
        except ValueError:
            pass
        else:
            raise AssertionError("bad receipt accepted")
    print("R24_SYNTHETIC_TESTS_PASS")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        selftest()
    elif not sys.argv[1:]:
        try:
            main()
        except Exception:
            notify("blocked or status uncertain | no automatic retry")
            raise SystemExit("R24_BLOCKED_NO_RETRY") from None
    else:
        raise SystemExit("invalid arguments")
