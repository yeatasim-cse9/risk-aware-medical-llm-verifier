"""Private CPU historical partition metadata counts; no labels or article text."""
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

# Frozen grouping/eligibility copied verbatim from e9dd8884782e9526ad7e1492e32e8482de3ee42b.
RUNNER = "import hashlib\nimport json\nfrom pathlib import Path\nLICENSES = {\"CC BY\", \"CC BY-SA\", \"CC0\"}\nLABELS = (\"significantly decreased\", \"no significant difference\", \"significantly increased\")\n\ndef norm(s):\n    return \" \".join(s.lower().split()) if isinstance(s,str) else \"\"\n\ndef reference(row):\n    label = norm(row[\"label\"])\n    answers = row[\"answer\"]\n    if label not in LABELS or not isinstance(answers,list) or not answers:\n        return None\n    return label if all(norm(a)==label for a in answers) else None\n\ndef eligible(r):\n    return (r.get(\"screen\")==\"preliminary_rights_candidate\"\n            and r.get(\"license_code\") in LICENSES\n            and r.get(\"is_pmc_openaccess\") is True\n            and r.get(\"is_retracted\") is False\n            and r.get(\"version_count\")==1\n            and bool(r.get(\"doi\") and r.get(\"pmid\") and r.get(\"title_sha256\")))\n\ndef group_map(inventory):\n    # Connect all article components and title-derived trial IDs before filtering.\n    parent={r[\"pmcid\"]:r[\"pmcid\"] for r in inventory}\n    def root(a):\n        while parent[a]!=a:\n            parent[a]=parent[parent[a]]\n            a=parent[a]\n        return a\n    seen={}\n    for r in inventory:\n        a=r[\"pmcid\"]\n        keys=[(\"component\", str(r[\"provisional_exact_match_component\"]))]\n        keys += [(\"trial\",norm(t)) for t in r.get(\"title_trial_ids\",[]) if norm(t)]\n        for k in keys:\n            if k in seen:\n                x,y=root(a),root(seen[k])\n                parent[max(x,y)]=min(x,y)\n            else:\n                seen[k]=a\n    return {a:root(a) for a in parent}\n\ndef evaluation(group):\n    return int(hashlib.sha256((\"r13g-v1:\"+str(group)).encode()).hexdigest(),16)%4==0\n\n\ndef verify(root, c):\n    paths = list(root.rglob(\"R13E_PRIVATE_METADATA_INVENTORY.json\"))\n    if len(paths) != 1 or not paths[0].is_file():\n        raise ValueError(\"INVENTORY_MISSING\")\n    raw = paths[0].read_bytes()\n    if hashlib.sha256(raw).hexdigest() != c[\"inventory_sha256\"]:\n        raise ValueError(\"INVENTORY_HASH_MISMATCH\")\n    rows = json.loads(raw)\n    by = {r[\"pmcid\"]:r for r in rows}\n    if len(by) != len(rows) or not by:\n        raise ValueError(\"INVALID_INVENTORY\")\n    if any(type(r[\"rows\"]) is not int or r[\"rows\"] <= 0 for r in rows):\n        raise ValueError(\"INVALID_ROW_COUNT\")\n    if sum(r[\"rows\"] for r in rows) != c[\"rows\"]:\n        raise ValueError(\"TOTAL_ROWS_MISMATCH\")\n    groups = group_map(rows)\n    selected = sorted(a for a,r in by.items() if eligible(r))\n    if len(selected) != c[\"candidate_articles\"] or sum(by[a][\"rows\"] for a in selected) != c[\"candidate_rows\"]:\n        raise ValueError(\"CANDIDATE_COUNTS_MISMATCH\")\n    split = {a:evaluation(groups[a]) for a in selected}\n    partition_sha = hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()\n    dev = [a for a in selected if not split[a]]\n    ev = [a for a in selected if split[a]]\n    dg = {groups[a] for a in dev}\n    eg = {groups[a] for a in ev}\n    if not dg or not eg or dg & eg:\n        raise ValueError(\"INVALID_PARTITION\")\n    return {\"status\":\"DEVELOPMENT_METADATA_COUNTS_COMPLETE\",\"inventory_sha256\":c[\"inventory_sha256\"],\n            \"partition_sha256\":partition_sha,\"historical_articles\":len(rows),\"historical_rows\":c[\"rows\"],\n            \"candidate_articles\":len(selected),\"candidate_rows\":c[\"candidate_rows\"],\n            \"development_articles\":len(dev),\"development_rows\":sum(by[a][\"rows\"] for a in dev),\n            \"development_groups\":len(dg),\"evaluation_articles\":len(ev),\n            \"evaluation_rows\":sum(by[a][\"rows\"] for a in ev),\"evaluation_groups\":len(eg),\n            \"group_overlap\":len(dg & eg),\"study_family_independence_established\":False,\n            \"development_label_eligibility_established\":False,\"physically_isolated_development_asset_verified\":False,\n            \"parquet_opened\":False,\"gpu_requested\":False}\n"

def notify(message):
    try:
        data = urllib.parse.urlencode({"chat_id": os.environ["TELEGRAM_CHAT_ID"],
            "text": "MASTER 01F-R32 | " + message}).encode()
        url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"] + "/sendMessage"
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as response:
            require(json.load(response).get("ok") is True)
    except Exception:
        print("R32_TELEGRAM_UNCONFIRMED", flush=True)

def package(path, c, kernel):
    code = RUNNER + "\ntry:\n    receipt = verify(Path('/kaggle/input'), " + repr({k:c[k] for k in ("inventory_sha256","rows","candidate_articles","candidate_rows")}) + ")\n    receipt.update(run_id=" + repr(c["run_id"]) + ", source_commit=" + repr(c["source_commit"]) + ")\n    Path('/kaggle/working/R32_RECEIPT.json').write_text(json.dumps(receipt))\nexcept Exception:\n    raise RuntimeError('R32_PRIVATE_CHECK_FAILED') from None\n"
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
    a=json.loads(path.read_text())
    fixed={"status":"DEVELOPMENT_METADATA_COUNTS_COMPLETE","inventory_sha256":c["inventory_sha256"],
           "run_id":c["run_id"],"source_commit":c["source_commit"],"historical_rows":c["rows"],
           "candidate_articles":c["candidate_articles"],"candidate_rows":c["candidate_rows"],
           "group_overlap":0,"study_family_independence_established":False,"development_label_eligibility_established":False,
           "physically_isolated_development_asset_verified":False,"parquet_opened":False,"gpu_requested":False}
    keys={"historical_articles","development_articles","development_rows","development_groups",
          "evaluation_articles","evaluation_rows","evaluation_groups"}
    require(set(a)==set(fixed)|keys|{"partition_sha256"})
    require(all(a[k]==v and type(a[k]) is type(v) for k,v in fixed.items()))
    require(all(type(a[k]) is int and a[k]>0 for k in keys))
    require(len(a["partition_sha256"])==64 and all(x in "0123456789abcdef" for x in a["partition_sha256"]))
    require(a["candidate_articles"]<=a["historical_articles"]<=a["historical_rows"])
    require(a["development_articles"]+a["evaluation_articles"]==a["candidate_articles"])
    require(a["development_rows"]+a["evaluation_rows"]==a["candidate_rows"])
    for p in ("development","evaluation"):
        require(a[p+"_groups"]<=a[p+"_articles"]<=a[p+"_rows"])

def main():
    require(os.environ.get("GITHUB_RUN_ATTEMPT") == "1")
    c = config()
    c.update(run_id=os.environ["GITHUB_RUN_ID"], source_commit=os.environ["GITHUB_SHA"])
    kernel = c["dataset_source"].split("/")[0] + "/master-01f-r32-private-development"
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
                cli("kernels", "output", kernel, "-p", tmp, "--file-pattern", "^R32_RECEIPT[.]json$")
                validate_receipt(Path(tmp) / "R32_RECEIPT.json", c)
            print("R32_DEVELOPMENT_METADATA_COUNTS_PASS", flush=True)
            notify("COMPLETE | development metadata counts verified | label isolation pending")
            return
        require(s in ACTIVE or (s == "missing" and time.monotonic() - start < 120))
        time.sleep(30)
    raise ValueError("R32_MONITOR_TIMEOUT")

def selftest():
    ns={}
    exec(RUNNER,ns)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        ids=[str(i) for i in range(1,100)]
        d=next(x for x in ids if not ns["evaluation"](x))
        e=next(x for x in ids if ns["evaluation"](x))
        common={"screen":"preliminary_rights_candidate","license_code":"CC BY","is_pmc_openaccess":True,
                "is_retracted":False,"version_count":1,"doi":"test","pmid":"test","title_sha256":"test",
                "title_trial_ids":[]}
        rows=[dict(common,pmcid=d,provisional_exact_match_component="d",rows=2),
              dict(common,pmcid=e,provisional_exact_match_component="e",rows=3)]
        raw=json.dumps(rows).encode()
        (p/"R13E_PRIVATE_METADATA_INVENTORY.json").write_bytes(raw)
        (p/"train-00000-of-00001.parquet").write_bytes(b"not opened")
        c={"inventory_sha256":hashlib.sha256(raw).hexdigest(),"rows":5,"candidate_articles":2,"candidate_rows":5,
           "dataset_source":"owner/example","run_id":"1","source_commit":"a"*40}
        a=ns["verify"](p,c)
        require(a["development_groups"]==a["evaluation_groups"]==1 and a["development_rows"]==2 and a["evaluation_rows"]==3)
        require(a["partition_sha256"]==hashlib.sha256(json.dumps({d:False,e:True},sort_keys=True).encode()).hexdigest())
        package(p,c,"owner/example")
        m=json.loads((p/"kernel-metadata.json").read_text())
        require(m["is_private"] and not m["enable_gpu"] and not m["enable_tpu"] and not m["enable_internet"])
        a.update(run_id="1",source_commit="a"*40)
        rp=p/"receipt.json"
        rp.write_text(json.dumps(a));validate_receipt(rp,c)
        for change in ({"development_groups":2},{"group_overlap":1},{"development_rows":4},{"parquet_opened":True}):
            rp.write_text(json.dumps(dict(a,**change)))
            try: validate_receipt(rp,c)
            except ValueError: pass
            else: raise AssertionError("invalid receipt accepted")
        for change in ({"inventory_sha256":"0"*64},{"candidate_rows":6}):
            try: ns["verify"](p,dict(c,**change))
            except ValueError: pass
            else: raise AssertionError("invalid input accepted")
    print("R32_SYNTHETIC_TESTS_PASS")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        selftest()
    elif not sys.argv[1:]:
        try:
            main()
        except Exception:
            notify("blocked or status uncertain | no automatic retry")
            raise SystemExit("R32_BLOCKED_NO_RETRY") from None
    else:
        raise SystemExit("invalid arguments")
