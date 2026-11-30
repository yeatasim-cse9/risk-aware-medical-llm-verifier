"""Private CPU development row-group isolation preflight; no labels or article text."""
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
RUNNER = "import hashlib\nimport json\nfrom pathlib import Path\nLICENSES = {\"CC BY\", \"CC BY-SA\", \"CC0\"}\nLABELS = (\"significantly decreased\", \"no significant difference\", \"significantly increased\")\n\ndef norm(s):\n    return \" \".join(s.lower().split()) if isinstance(s,str) else \"\"\n\ndef reference(row):\n    label = norm(row[\"label\"])\n    answers = row[\"answer\"]\n    if label not in LABELS or not isinstance(answers,list) or not answers:\n        return None\n    return label if all(norm(a)==label for a in answers) else None\n\ndef eligible(r):\n    return (r.get(\"screen\")==\"preliminary_rights_candidate\"\n            and r.get(\"license_code\") in LICENSES\n            and r.get(\"is_pmc_openaccess\") is True\n            and r.get(\"is_retracted\") is False\n            and r.get(\"version_count\")==1\n            and bool(r.get(\"doi\") and r.get(\"pmid\") and r.get(\"title_sha256\")))\n\ndef group_map(inventory):\n    # Connect all article components and title-derived trial IDs before filtering.\n    parent={r[\"pmcid\"]:r[\"pmcid\"] for r in inventory}\n    def root(a):\n        while parent[a]!=a:\n            parent[a]=parent[parent[a]]\n            a=parent[a]\n        return a\n    seen={}\n    for r in inventory:\n        a=r[\"pmcid\"]\n        keys=[(\"component\", str(r[\"provisional_exact_match_component\"]))]\n        keys += [(\"trial\",norm(t)) for t in r.get(\"title_trial_ids\",[]) if norm(t)]\n        for k in keys:\n            if k in seen:\n                x,y=root(a),root(seen[k])\n                parent[max(x,y)]=min(x,y)\n            else:\n                seen[k]=a\n    return {a:root(a) for a in parent}\n\ndef evaluation(group):\n    return int(hashlib.sha256((\"r13g-v1:\"+str(group)).encode()).hexdigest(),16)%4==0\n\n\ndef verify_inventory(root, c):\n    paths = list(root.rglob(\"R13E_PRIVATE_METADATA_INVENTORY.json\"))\n    if len(paths) != 1 or not paths[0].is_file():\n        raise ValueError(\"INVENTORY_MISSING\")\n    raw = paths[0].read_bytes()\n    if hashlib.sha256(raw).hexdigest() != c[\"inventory_sha256\"]:\n        raise ValueError(\"INVENTORY_HASH_MISMATCH\")\n    rows = json.loads(raw)\n    by = {r[\"pmcid\"]:r for r in rows}\n    if len(by) != len(rows) or not by:\n        raise ValueError(\"INVALID_INVENTORY\")\n    if any(type(r[\"rows\"]) is not int or r[\"rows\"] <= 0 for r in rows):\n        raise ValueError(\"INVALID_ROW_COUNT\")\n    if sum(r[\"rows\"] for r in rows) != c[\"rows\"]:\n        raise ValueError(\"TOTAL_ROWS_MISMATCH\")\n    groups = group_map(rows)\n    selected = sorted(a for a,r in by.items() if eligible(r))\n    if len(selected) != c[\"candidate_articles\"] or sum(by[a][\"rows\"] for a in selected) != c[\"candidate_rows\"]:\n        raise ValueError(\"CANDIDATE_COUNTS_MISMATCH\")\n    split = {a:evaluation(groups[a]) for a in selected}\n    partition_sha = hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()\n    dev = [a for a in selected if not split[a]]\n    ev = [a for a in selected if split[a]]\n    dg = {groups[a] for a in dev}\n    eg = {groups[a] for a in ev}\n    if not dg or not eg or dg & eg:\n        raise ValueError(\"INVALID_PARTITION\")\n    return {\"status\":\"DEVELOPMENT_METADATA_COUNTS_COMPLETE\",\"inventory_sha256\":c[\"inventory_sha256\"],\n            \"partition_sha256\":partition_sha,\"historical_articles\":len(rows),\"historical_rows\":c[\"rows\"],\n            \"candidate_articles\":len(selected),\"candidate_rows\":c[\"candidate_rows\"],\n            \"development_articles\":len(dev),\"development_rows\":sum(by[a][\"rows\"] for a in dev),\n            \"development_groups\":len(dg),\"evaluation_articles\":len(ev),\n            \"evaluation_rows\":sum(by[a][\"rows\"] for a in ev),\"evaluation_groups\":len(eg),\n            \"group_overlap\":len(dg & eg),\"study_family_independence_established\":False,\n            \"development_label_eligibility_established\":False,\"physically_isolated_development_asset_verified\":False,\n            \"parquet_opened\":False,\"gpu_requested\":False}\n\nimport collections\ndef verify(root,c):\n    import pyarrow.parquet as pq\n    a=verify_inventory(root,c)\n    p=list(root.rglob(\"train-00000-of-00001.parquet\"))\n    if len(p)!=1 or not p[0].is_file() or p[0].stat().st_size!=c[\"dataset_bytes\"]:\n        raise ValueError(\"SOURCE_FILE\")\n    p=p[0]\n    h=hashlib.sha256()\n    with p.open(\"rb\") as f:\n        for chunk in iter(lambda:f.read(1024*1024),b\"\"):\n            h.update(chunk)\n    if h.hexdigest()!=c[\"dataset_sha256\"]:\n        raise ValueError(\"SOURCE_HASH\")\n    inv=list(root.rglob(\"R13E_PRIVATE_METADATA_INVENTORY.json\"))[0]\n    rows=json.loads(inv.read_bytes())\n    by={r[\"pmcid\"]:r for r in rows}\n    groups=group_map(rows)\n    dev={k for k,v in by.items() if eligible(v) and not evaluation(groups[k])}\n    ev={k for k,v in by.items() if eligible(v) and evaluation(groups[k])}\n    count=collections.Counter()\n    ids=set()\n    summary={\"pure_development_row_groups\":0,\"mixed_development_row_groups\":0,\"nondevelopment_row_groups\":0,\n             \"pure_development_rows\":0,\"mixed_development_rows\":0}\n    f=pq.ParquetFile(p,pre_buffer=False)\n    try:\n        if f.metadata.num_rows!=c[\"rows\"] or f.num_row_groups<1:\n            raise ValueError(\"SOURCE_ROWS\")\n        for i in range(f.num_row_groups):\n            t=f.read_row_group(i,columns=[\"id\",\"pmcid\",\"document_id\"],use_threads=False)\n            if t.column_names!=[\"id\",\"pmcid\",\"document_id\"] or t.num_rows!=f.metadata.row_group(i).num_rows or t.num_rows<1:\n                raise ValueError(\"ID_PROJECTION\")\n            n=0\n            for x in t.to_pylist():\n                k=x[\"pmcid\"]; rid=x[\"id\"]\n                if k not in by or rid is None or rid in ids or str(x[\"document_id\"]) not in by[k][\"document_ids\"]:\n                    raise ValueError(\"IDENTITY\")\n                ids.add(rid);count[k]+=1;n+=int(k in dev)\n            if n==t.num_rows:\n                summary[\"pure_development_row_groups\"]+=1\n                summary[\"pure_development_rows\"]+=n\n            elif n:\n                summary[\"mixed_development_row_groups\"]+=1\n                summary[\"mixed_development_rows\"]+=n\n            else:\n                summary[\"nondevelopment_row_groups\"]+=1\n        rg=f.num_row_groups\n    finally:\n        f.close()\n    if count!={k:r[\"rows\"] for k,r in by.items()} or len(ids)!=c[\"rows\"]:\n        raise ValueError(\"INVENTORY_RECONCILE\")\n    if summary[\"pure_development_rows\"]+summary[\"mixed_development_rows\"]!=a[\"development_rows\"]:\n        raise ValueError(\"DEV_RECONCILE\")\n    a.update(summary,status=\"ROWGROUP_ISOLATION_PREFLIGHT_COMPLETE\",dataset_sha256=c[\"dataset_sha256\"],\n             row_groups=rg,parquet_opened=True,id_columns_decoded=True,label_values_decoded=False,\n             article_text_decoded=False,full_development_rowgroup_projection_possible=summary[\"mixed_development_rows\"]==0,\n             isolated_asset_created=False)\n    return a\n"

def notify(message):
    try:
        data = urllib.parse.urlencode({"chat_id": os.environ["TELEGRAM_CHAT_ID"],
            "text": "MASTER 01F-R34 | " + message}).encode()
        url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"] + "/sendMessage"
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as response:
            require(json.load(response).get("ok") is True)
    except Exception:
        print("R34_TELEGRAM_UNCONFIRMED", flush=True)

def package(path, c, kernel):
    code = RUNNER + "\ntry:\n    receipt = verify(Path('/kaggle/input'), " + repr({k:c[k] for k in ("inventory_sha256","rows","candidate_articles","candidate_rows","dataset_sha256","dataset_bytes")}) + ")\n    receipt.update(run_id=" + repr(c["run_id"]) + ", source_commit=" + repr(c["source_commit"]) + ")\n    Path('/kaggle/working/R34_RECEIPT.json').write_text(json.dumps(receipt))\nexcept Exception:\n    raise RuntimeError('R34_PRIVATE_CHECK_FAILED') from None\n"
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
    fixed={"status":"ROWGROUP_ISOLATION_PREFLIGHT_COMPLETE","inventory_sha256":c["inventory_sha256"],
           "run_id":c["run_id"],"source_commit":c["source_commit"],"historical_rows":c["rows"],
           "candidate_articles":c["candidate_articles"],"candidate_rows":c["candidate_rows"],
           "group_overlap":0,"study_family_independence_established":False,"development_label_eligibility_established":False,
           "physically_isolated_development_asset_verified":False,"parquet_opened":True,"gpu_requested":False,"dataset_sha256":c["dataset_sha256"],"id_columns_decoded":True,"label_values_decoded":False,"article_text_decoded":False,"isolated_asset_created":False}
    keys={"historical_articles","development_articles","development_rows","development_groups",
          "evaluation_articles","evaluation_rows","evaluation_groups"}
    extra={"row_groups","pure_development_row_groups","mixed_development_row_groups","nondevelopment_row_groups","pure_development_rows","mixed_development_rows"}
    require(set(a)==set(fixed)|keys|extra|{"partition_sha256","full_development_rowgroup_projection_possible"})
    require(all(type(a[k]) is int and a[k]>=0 for k in extra))
    require(a["row_groups"]>0 and a["row_groups"]==sum(a[k] for k in ("pure_development_row_groups","mixed_development_row_groups","nondevelopment_row_groups")))
    require(a["pure_development_rows"]+a["mixed_development_rows"]==a["development_rows"])
    require(type(a["full_development_rowgroup_projection_possible"]) is bool and a["full_development_rowgroup_projection_possible"]==(a["mixed_development_rows"]==0))
    for k in ("pure","mixed"):
        require((a[k+"_development_rows"]==0)==(a[k+"_development_row_groups"]==0))
        require(a[k+"_development_rows"]>=a[k+"_development_row_groups"])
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
    kernel = c["dataset_source"].split("/")[0] + "/master-01f-r34-private-isolation"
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
                cli("kernels", "output", kernel, "-p", tmp, "--file-pattern", "^R34_RECEIPT[.]json$")
                validate_receipt(Path(tmp) / "R34_RECEIPT.json", c)
            print("R34_ROWGROUP_ISOLATION_PREFLIGHT_PASS", flush=True)
            notify("COMPLETE | row-group isolation preflight verified | no label decoding")
            return
        require(s in ACTIVE or (s == "missing" and time.monotonic() - start < 120))
        time.sleep(30)
    raise ValueError("R34_MONITOR_TIMEOUT")

def selftest():
    import pyarrow as pa
    import pyarrow.parquet as pq
    ns={};exec(RUNNER,ns)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        ids=[str(i) for i in range(1,100)]
        d=next(x for x in ids if not ns["evaluation"](x))
        e=next(x for x in ids if ns["evaluation"](x))
        common={"screen":"preliminary_rights_candidate","license_code":"CC BY","is_pmc_openaccess":True,"is_retracted":False,
                "version_count":1,"doi":"test","pmid":"test","title_sha256":"test","title_trial_ids":[],"document_ids":["doc"]}
        rows=[dict(common,pmcid=d,provisional_exact_match_component="d",rows=2),
              dict(common,pmcid=e,provisional_exact_match_component="e",rows=3)]
        raw=json.dumps(rows).encode()
        (p/"R13E_PRIVATE_METADATA_INVENTORY.json").write_bytes(raw)
        pp=p/"train-00000-of-00001.parquet"
        c={"inventory_sha256":hashlib.sha256(raw).hexdigest(),"rows":5,"candidate_articles":2,"candidate_rows":5,
           "dataset_source":"owner/example","run_id":"1","source_commit":"a"*40}
        for size,expected in [(1,True),(5,False)]:
            pq.write_table(pa.table({"id":[1,2,3,4,5],"pmcid":[d,d,e,e,e],"document_id":["doc"]*5,
                                     "label":["synthetic"]*5,"Article_Content":["synthetic"]*5}),pp,row_group_size=size)
            c.update(dataset_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),dataset_bytes=pp.stat().st_size)
            a=ns["verify"](p,c)
            require(a["full_development_rowgroup_projection_possible"] is expected)
            require(a["pure_development_rows"]==(2 if expected else 0))
            require(a["mixed_development_rows"]==(0 if expected else 2))
            package(p,c,"owner/example")
            a.update(run_id="1",source_commit="a"*40)
            rp=p/"receipt.json";rp.write_text(json.dumps(a));validate_receipt(rp,c)
            a["label_values_decoded"]=True;rp.write_text(json.dumps(a))
            try: validate_receipt(rp,c)
            except ValueError: pass
            else: raise AssertionError("invalid receipt accepted")
        try: ns["verify"](p,dict(c,dataset_sha256="0"*64))
        except ValueError: pass
        else: raise AssertionError("bad hash accepted")
    print("R34_SYNTHETIC_TESTS_PASS")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        selftest()
    elif not sys.argv[1:]:
        try:
            main()
        except Exception:
            notify("blocked or status uncertain | no automatic retry")
            raise SystemExit("R34_BLOCKED_NO_RETRY") from None
    else:
        raise SystemExit("invalid arguments")
