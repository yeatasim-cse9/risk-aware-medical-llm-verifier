"""Public PMC metadata prefetch; private offline conservative candidate screen."""
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"

def download(url, limit):
    with urllib.request.urlopen(url, timeout=15) as response:
        if response.geturl() != url:
            raise ValueError("UNEXPECTED_REDIRECT")
        raw = response.read(limit+1)
    if len(raw)>limit:
        raise ValueError("RESPONSE_LIMIT")
    return raw

def get_metadata(pid):
    # Only public training IDs; never receives historical inventory.
    if not re.fullmatch(r"[1-9][0-9]*",pid):
        raise ValueError("INVALID_PUBLIC_ID")
    prefix = "metadata/PMC"+pid+"."
    url = BUCKET+"?"+urllib.parse.urlencode({"list-type":"2","prefix":prefix})
    try:
        root=ET.fromstring(download(url,65536))
        if root.tag != NS+"ListBucketResult" or root.findtext(NS+"IsTruncated")!="false":
            return {"state":"unresolved"}
        keys=[x.text for x in root.findall(NS+"Contents/"+NS+"Key")]
        if not keys:
            return {"state":"not_distributed"}
        if not all(re.fullmatch(re.escape(prefix)+r"[1-9][0-9]*\.json",k or "") for k in keys):
            return {"state":"unresolved"}
        if len(keys)!=1:
            return {"state":"multiple_distributed_versions"}
        key=keys[0]
        raw=download(BUCKET+key,262144)
        record=json.loads(raw)
        if str(record.get("pmcid")).upper() not in {pid,"PMC"+pid}:
            return {"state":"unresolved"}
        version=key.split(".")[-2]
        if str(record.get("version"))!=version:
            return {"state":"unresolved"}
        fields=("pmid","doi","title","is_pmc_openaccess","is_manuscript","is_retracted","license_code")
        return {"state":"metadata","version":version,"metadata_sha256":hashlib.sha256(raw).hexdigest(),
                **{k:record.get(k) for k in fields}}
    except Exception:
        return {"state":"unresolved"}

def collect(ids):
    start=time.monotonic()
    result={}
    # bounded batches, no retry of remote failures; unresolved is excluded.
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0,len(ids),32):
            if time.monotonic()-start>1500:
                break
            batch=ids[i:i+32]
            result.update(zip(batch,pool.map(get_metadata,batch)))
    result.update({p:{"state":"unresolved"} for p in ids if p not in result})
    return result

# This section is copied to the offline Kaggle runner; no network methods.
OFFLINE = r'''
import collections
import hashlib
import json
import re
from pathlib import Path

def norm_pmc(v):
    m=re.fullmatch(r"(?:PMC)?([1-9][0-9]*)",str(v).strip(),re.I)
    if not m or isinstance(v,bool):
        raise ValueError("INVALID_PMCID")
    return m.group(1)

def doi(v):
    if not isinstance(v,str):
        return ""
    s=re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)","",v.strip().lower())
    return s if re.fullmatch(r"10\.\d{4,9}/\S+",s) else ""

def pmid(v):
    s=str(v).strip()
    return s if re.fullmatch(r"[1-9][0-9]*",s) and not isinstance(v,bool) else ""

def title_hashes(s):
    if not isinstance(s,str) or not s.strip():
        return set()
    variants={s,s.strip(),s.strip().lower()," ".join(s.lower().split())," ".join(s.casefold().split())}
    return {hashlib.sha256(x.encode()).hexdigest() for x in variants}

def trial_ids(s):
    if not isinstance(s,str):
        return set()
    return {re.sub(r"[\s-]","",x.upper()) for x in re.findall(r"\b(?:NCT[\s-]?\d{8}|ISRCTN[\s-]?\d{8}|ACTRN[\s-]?\d{14}|UMIN[\s-]?\d{9}|ChiCTR[\w-]*\d+)\b",s,re.I)}

def screen(root,expected,public):
    paths=list(root.rglob("R13E_PRIVATE_METADATA_INVENTORY.json"))
    if len(paths)!=1 or not paths[0].is_file():
        raise ValueError("INVENTORY_MISSING")
    raw=paths[0].read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("INVENTORY_HASH_MISMATCH")
    rows=json.loads(raw)
    historical={norm_pmc(r["pmcid"]):r for r in rows}
    if len(historical)!=len(rows) or not rows:
        raise ValueError("HISTORICAL_DUPLICATE")
    if any(norm_pmc(k)!=k for k in public):
        raise ValueError("INVALID_EXTERNAL_IDS")
    old_dois={doi(r.get("doi")) for r in rows}-{""}
    old_pmids={pmid(r.get("pmid")) for r in rows}-{""}
    old_titles={r.get("title_sha256") for r in rows if isinstance(r.get("title_sha256"),str)}
    old_trials=set()
    for r in rows:
        for v in r.get("title_trial_ids",[]):
            old_trials |= trial_ids(v)
    candidates=set(public)-set(historical)
    counts=collections.Counter()
    for p in sorted(candidates):
        m=public[p]
        state=m.get("state")
        if state!="metadata":
            if state not in {"unresolved","not_distributed","multiple_distributed_versions"}:
                raise ValueError("INVALID_METADATA_STATE")
            counts[state]+=1
        elif m.get("is_retracted") is not False:
            counts["retracted_or_unknown"]+=1
        elif m.get("is_pmc_openaccess") is not True or m.get("is_manuscript") is not False or str(m.get("license_code","")).upper() not in {"CC BY","CC-BY","CC BY 4.0","CC-BY-4.0","CC0","CC0 1.0","CC0-1.0"}:
            counts["license_or_type_not_cleared"]+=1
        elif not doi(m.get("doi")) or not pmid(m.get("pmid")) or not title_hashes(m.get("title")):
            counts["identifier_missing"]+=1
        elif doi(m["doi"]) in old_dois or pmid(m["pmid"]) in old_pmids or title_hashes(m["title"]) & old_titles or trial_ids(m["title"]) & old_trials:
            counts["cross_identifier_or_title_trial_match"]+=1
        else:
            counts["preliminary_metadata_pass"]+=1
    return {"status":"PRELIMINARY_METADATA_SCREEN_COMPLETE","inventory_sha256":expected,
            "historical_articles":len(historical),"external_articles":len(public),
            "exact_overlap":len(set(public)&set(historical)),"candidate_articles":len(candidates),
            "historical_doi_available":sum(bool(doi(r.get("doi"))) for r in rows),
            "historical_pmid_available":sum(bool(pmid(r.get("pmid"))) for r in rows),
            "historical_title_digest_available":len(old_titles),
            "counts":dict(sorted(counts.items())), "study_family_independence_established":False,
            "final_license_clearance_established":False,"parquet_opened":False,"gpu_requested":False}
'''
