"""R61 read-only Kaggle quota and duplicate-slot preflight. Never submits a kernel."""
from __future__ import annotations
import hashlib, os, re, subprocess
from kaggle_status import check

R61_KERNEL = "yeatasimbillah/medical-llm-r61-qwen-pilot"
PRIOR_KERNEL = "yeatasimbillah/master-01f-r13h-private-gpu-v3"
STAGE = "initialization"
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

def quota_failure_class(text: str) -> str:
    low=text.lower()
    if "401" in low or "unauthorized" in low or "authentication required" in low: return "AUTH_OR_TOKEN_REJECTED"
    if "403" in low or "forbidden" in low: return "QUOTA_ENDPOINT_FORBIDDEN"
    if "404" in low or "not found" in low: return "QUOTA_ENDPOINT_NOT_FOUND"
    if "429" in low or "rate limit" in low: return "API_RATE_LIMIT"
    if "timeout" in low: return "API_TIMEOUT"
    if "invalid choice" in low or "no such command" in low: return "CLI_COMMAND_UNAVAILABLE"
    return "UNCLASSIFIED_API_FAILURE"

def safe_error(text: str) -> str:
    text=ANSI.sub("",text)
    text=re.sub(r"(?i)bearer\s+\S+","Bearer [REDACTED]",text)
    text=re.sub(r"(?i)(token|secret|password|authorization)(\s*[:=]\s*)\S+",r"\1\2[REDACTED]",text)
    text=re.sub(r"https?://\S+", "[URL_REDACTED]", text)
    text=re.sub(r"\b[A-Za-z0-9_-]{32,}\b","[LONG_VALUE_REDACTED]",text)
    return " ".join(text.split())[:240]

def run():
    global STAGE
    STAGE="secret"
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("KAGGLE_API_TOKEN_MISSING")
    STAGE="quota"
    p=subprocess.run(["kaggle","quota"],capture_output=True,text=True,timeout=90)
    combined=(p.stdout or "")+"\n"+(p.stderr or "")
    if p.returncode != 0:
        kind=quota_failure_class(combined)
        print("R61_KAGGLE_QUOTA_ENDPOINT=FAILED")
        print("R61_QUOTA_FAILURE_CLASS="+kind)
        print("R61_QUOTA_EXIT_CODE="+str(p.returncode))
        print("R61_QUOTA_SAFE_ERROR="+safe_error(combined))
        print("R61_QUOTA_RESPONSE_SHA256="+hashlib.sha256(combined.encode()).hexdigest())
        if kind=="AUTH_OR_TOKEN_REJECTED":
            raise RuntimeError("KAGGLE_API_AUTH_REQUIRED")
        raise RuntimeError("KAGGLE_QUOTA_ENDPOINT_FAILED")
    print("R61_KAGGLE_QUOTA_ENDPOINT=PASS")
    rows=quota_lines(combined)
    if rows:
        for row in rows: print("R61_QUOTA="+row)
    else:
        print("R61_QUOTA_DETAIL=UNPARSED")
        print("R61_QUOTA_RESPONSE_SHA256="+hashlib.sha256(combined.encode()).hexdigest())
    STAGE="prior-kernel-status"
    prior=check(PRIOR_KERNEL,"any")
    STAGE="target-kernel-status"
    target=check(R61_KERNEL,"any")
    if target != "missing":
        raise RuntimeError("R61_TARGET_SLOT_EXISTS_NO_RESUBMISSION")
    print("R61_PRIOR_R13H_V3_STATUS="+prior.upper())
    print("R61_TARGET_SLOT=MISSING")
    print("R61_GPU_SUBMISSION=NOT_PERFORMED")
    print("R61_GPU_CONSUMED_BY_PREFLIGHT=ZERO")
    print("R61_READONLY_PREFLIGHT=PASS")

if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        code=str(exc)
        allowed={"KAGGLE_API_TOKEN_MISSING","KAGGLE_API_AUTH_REQUIRED",
                 "KAGGLE_QUOTA_ENDPOINT_FAILED","R61_TARGET_SLOT_EXISTS_NO_RESUBMISSION"}
        print("R61_PREFLIGHT_BLOCKED="+(code if code in allowed else "STAGE_"+STAGE.upper().replace("-","_")))
        raise SystemExit(1) from None
