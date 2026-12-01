"""R63 explicit single authorized GPU submission. Status-only monitor; no result bytes."""
import hashlib, json, os, re, subprocess, tempfile, time, urllib.request, urllib.parse
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPO="yeatasim-cse9/risk-aware-medical-llm-verifier"
KERNEL="yeatasimbillah/medical-llm-r61-qwen-pilot"
WORKFLOW="r63-authorized-one-run.yml"
NB="R63_Qwen_Pilot.ipynb"
NOTEBOOK_BLOB="5453082471b91c7508e6ae62e9362d7c03344c73"
META_BLOB="9102a0e2ccd1abcc314b88093d792c694167099c"
RUNNER_BLOB="55dd00bcc64acc93be617c49e93d9bd6ca76bc53"
STAGE="INIT"
SUBMISSION_ATTEMPTED=False

def require(ok,code):
    if not ok: raise RuntimeError(code)

def mark(stage):
    global STAGE
    STAGE=stage
    print("R63_STAGE="+stage,flush=True)

def git_blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()

def pinned(path,digest):
    raw=path.read_bytes()
    require(git_blob(raw)==digest,"SOURCE_PIN")
    return raw

def quota_remaining(raw):
    rows=[]
    for line in raw.splitlines():
        m=re.fullmatch(r"\s*GPU\s+(\d+(?:\.\d+)?)h\s+(\d+(?:\.\d+)?)h\s+(\d+(?:\.\d+)?)h\s+\S+\s*",line,re.I)
        if m: rows.append(tuple(map(float,m.groups())))
    require(len(rows)==1,"QUOTA_SCHEMA")
    used,left,total=rows[0]
    require(total>0 and abs(used+left-total)<=.02 and left>=2,"QUOTA_INSUFFICIENT_OR_INCONSISTENT")
    return left

def one_dispatch():
    require(os.getenv("GITHUB_REPOSITORY")==REPO and os.getenv("GITHUB_EVENT_NAME")=="push" and os.getenv("GITHUB_REF")=="refs/heads/main","EVENT")
    require(os.getenv("GITHUB_RUN_ATTEMPT")=="1","NO_RETRY")
    req=urllib.request.Request("https://api.github.com/repos/"+REPO+"/actions/workflows/"+WORKFLOW+"/runs?per_page=2",
        headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json"})
    with urllib.request.urlopen(req,timeout=30) as r: obj=json.load(r)
    require(obj["total_count"]==1 and len(obj["workflow_runs"])==1,"ONE_RUN_LOCK")
    row=obj["workflow_runs"][0]
    require(str(row["id"])==os.environ["GITHUB_RUN_ID"] and row["head_sha"]==os.environ["GITHUB_SHA"] and row["event"]=="push","RUN_ID_LOCK")
    require(row.get("run_attempt")==1,"RUN_ATTEMPT_LOCK")

def notify(msg):
    token=os.getenv("TELEGRAM_BOT_TOKEN"); chat=os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat: print("R63_TELEGRAM_UNCONFIGURED",flush=True); return
    try:
        data=urllib.parse.urlencode({"chat_id":chat,"text":"MASTER 01F-R63 | "+msg}).encode()
        with urllib.request.urlopen(urllib.request.Request("https://api.telegram.org/bot"+token+"/sendMessage",data=data),timeout=15) as r:
            require(json.load(r).get("ok") is True,"TELEGRAM")
        print("R63_TELEGRAM_API_ACCEPTED",flush=True)
    except Exception: print("R63_TELEGRAM_DELIVERY_UNCONFIRMED",flush=True)

def cli(args):
    env={k:v for k,v in os.environ.items() if k not in {"GH_TOKEN","TELEGRAM_BOT_TOKEN","TELEGRAM_CHAT_ID"}}
    result=subprocess.run(["kaggle",*args],capture_output=True,text=True,timeout=90,env=env)
    require(result.returncode==0,"CLI_FAILED")
    return result.stdout

def cells(nb):
    return [(c["cell_type"],"".join(c["source"])) for c in nb["cells"]]

def build(directory):
    nb=json.loads(pinned(ROOT/"kernels/r63"/NB,NOTEBOOK_BLOB))
    meta=json.loads(pinned(ROOT/"kernels/r63/kernel-metadata.json",META_BLOB))
    pinned(ROOT/"scripts/r61_qwen_pilot_runner_v2.py",RUNNER_BLOB)
    require(meta["id"]==KERNEL and meta["is_private"] is True and meta["enable_gpu"] is False and meta["enable_internet"] is True,"META")
    require(meta["dataset_sources"]==["yeatasimbillah/r61-qwen-pilot-inputs"] and all(meta[k]==[] for k in ("competition_sources","kernel_sources","model_sources")),"SCOPE")
    original=cells(nb)
    require(len(original)==2 and original[1][0]=="code","CELLS")
    code=original[1][1]
    require(code.count('R61_GPU_AUTHORIZED = "NO"')==1,"CONSENT_MARKER")
    code=code.replace('R61_GPU_AUTHORIZED = "NO"','R61_GPU_AUTHORIZED = "YES"')
    compile(code,NB,"exec")
    nb["cells"][1]["source"]=code
    meta.update(enable_gpu=True,enable_tpu=False)
    (directory/NB).write_text(json.dumps(nb),encoding="utf-8")
    (directory/"kernel-metadata.json").write_text(json.dumps(meta),encoding="utf-8")
    return original

def submit():
    global SUBMISSION_ATTEMPTED
    mark("ONE_RUN_LOCK"); one_dispatch()
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    from r63_save_private_kernel import verify_dataset
    from r13h_model_gate import get_manifest
    mark("PRIVATE_DATASET_METADATA"); verify_dataset()
    mark("MODEL_METADATA"); manifest=get_manifest(); require(len(manifest)==11,"MANIFEST")
    mark("CLI_TIMEOUT_INTERFACE"); h=cli(["kernels","push","--help"]); require("--timeout" in h and "--accelerator" in h,"CLI_INTERFACE")
    api=KaggleApi(); api.authenticate()
    with tempfile.TemporaryDirectory(prefix="r63-one-shot-") as tmp:
        p=Path(tmp)
        mark("PINNED_PACKAGE"); original=build(p)
        mark("SAVED_KERNEL_VERSION")
        with api.build_kaggle_client() as client:
            req=ApiGetKernelRequest(); req.user_name,req.kernel_slug=KERNEL.split("/")
            remote=client.kernels.kernels_api_client.get_kernel(req)
        m=remote.metadata
        require(m is not None and m.current_version_number==1,"SAVED_VERSION_ONE_REQUIRED")
        require(m.is_private is True and m.enable_gpu is False and m.enable_internet is True,"SAVED_META")
        require(m.dataset_data_sources==["yeatasimbillah/r61-qwen-pilot-inputs"] and not m.competition_data_sources and not m.kernel_data_sources and not m.model_data_sources,"SAVED_SCOPE")
        require(cells(json.loads(remote.blob.source))==original,"SAVED_EXACT_CELLS")
        print("R63_SAVED_VERSION=1",flush=True)
        mark("FRESH_QUOTA"); left=quota_remaining(cli(["quota"]))
        print("R63_REMAINING_GPU_HOURS="+str(left),flush=True)
        one_dispatch()
        notify("controller started | one authorized bounded submission")
        mark("ONE_SUBMISSION"); SUBMISSION_ATTEMPTED=True
        # Same supported Kaggle CLI implementation, direct response rather than
        # parsing printed CLI output. timeout is server-side session_timeout_seconds.
        result=api.kernels_push(str(p),timeout="3600",acc="NvidiaTeslaT4",no_run=False)
        require(result is not None and not result.error and result.version_number==2,"PUSH_RESPONSE")
        require(not result.invalid_dataset_sources and not result.invalid_competition_sources and not result.invalid_kernel_sources and not result.invalid_model_sources,"PUSH_SOURCE_RESPONSE")
        print("R63_SUBMISSION_ACCEPTED_VERSION=2",flush=True)
    notify("submission accepted | version 2 | no retry")
    mark("MONITOR"); start=time.monotonic(); last=None
    while time.monotonic()-start<10800:
        s=api.kernels_status(KERNEL+"/2").status.name.upper()
        if s!=last:
            print("R63_REMOTE_STATE="+s,flush=True); last=s
            if s=="RUNNING": notify("Kaggle runtime RUNNING observed")
        if s=="COMPLETE":
            mark("REMOTE_COMPLETE"); notify("Kaggle COMPLETE | private output available | scoring pending")
            return
        require(s in {"QUEUED","PENDING","STARTING","INITIALIZING","RUNNING","WAITING","SCHEDULED"},"TERMINAL_OR_UNKNOWN")
        time.sleep(30)
    raise RuntimeError("MONITOR_DEADLINE")

if __name__=="__main__":
    try: submit()
    except Exception:
        print("R63_BLOCKED_STAGE="+STAGE,flush=True)
        print("R63_SUBMISSION_ATTEMPTED="+str(SUBMISSION_ATTEMPTED).upper(),flush=True)
        notify("controller blocked or failed | stage "+STAGE+" | no retry | review status")
        raise SystemExit(1) from None
