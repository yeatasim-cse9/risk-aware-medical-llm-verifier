"""R61 read-only Kaggle quota and duplicate-slot preflight. Never submits a kernel."""
from __future__ import annotations
import hashlib, os, re, subprocess
from kaggle_status import check

R61_KERNEL = "yeatasimbillah/medical-llm-r61-qwen-pilot"
PRIOR_KERNEL = "yeatasimbillah/master-01f-r13h-private-gpu-v3"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RELEVANT = re.compile(r"(gpu|accelerator|nvidia|t4|quota|remaining|used|hour)", re.I)
SENSITIVE = re.compile(r"(token|secret|password|authorization)\s*[:=]", re.I)

def quota_lines(text: str) -> list[str]:
    rows=[]
    for raw in ANSI.sub("", text).splitlines():
        line=" ".join(raw.split())
        if not line or SENSITIVE.search(line):
            continue
        if RELEVANT.search(line):
            rows.append(line[:240])
    return rows[:20]

def run():
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("KAGGLE_API_TOKEN_MISSING")
    p=subprocess.run(["kaggle","quota"],capture_output=True,text=True,timeout=90)
    if p.returncode != 0:
        raise RuntimeError("KAGGLE_QUOTA_ENDPOINT_FAILED")
    combined=(p.stdout or "")+"\n"+(p.stderr or "")
    rows=quota_lines(combined)
    print("R61_KAGGLE_QUOTA_ENDPOINT=PASS")
    if rows:
        for row in rows:
            print("R61_QUOTA="+row)
    else:
        print("R61_QUOTA_DETAIL=UNPARSED")
        print("R61_QUOTA_RESPONSE_SHA256="+hashlib.sha256(combined.encode()).hexdigest())
    check(PRIOR_KERNEL,"complete")
    target=check(R61_KERNEL,"any")
    if target != "missing":
        raise RuntimeError("R61_TARGET_SLOT_EXISTS_NO_RESUBMISSION")
    print("R61_PRIOR_R13H_V3=COMPLETE")
    print("R61_TARGET_SLOT=MISSING")
    print("R61_GPU_SUBMISSION=NOT_PERFORMED")
    print("R61_GPU_CONSUMED_BY_PREFLIGHT=ZERO")
    print("R61_READONLY_PREFLIGHT=PASS")

if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        code=str(exc)
        allowed={"KAGGLE_API_TOKEN_MISSING","KAGGLE_QUOTA_ENDPOINT_FAILED",
                 "R61_TARGET_SLOT_EXISTS_NO_RESUBMISSION"}
        print("R61_PREFLIGHT_BLOCKED="+(code if code in allowed else "STATUS_OR_API_REVIEW_REQUIRED"))
        raise SystemExit(1) from None
