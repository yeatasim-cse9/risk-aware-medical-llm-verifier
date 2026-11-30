"""One-shot private Kaggle CPU, public pinned source only, aggregate output."""
import json, os, sys, tempfile, time, urllib.parse, urllib.request
from pathlib import Path
from r13g_private_cpu_controller import config, cli, state, require
from kaggle_status import ACTIVE
ROOT=Path(__file__).resolve().parent
def notify(message):
    try:
        body=urllib.parse.urlencode({"chat_id":os.environ["TELEGRAM_CHAT_ID"],"text":"MASTER 01F-R37 | "+message}).encode()
        with urllib.request.urlopen(urllib.request.Request("https://api.telegram.org/bot"+os.environ["TELEGRAM_BOT_TOKEN"]+"/sendMessage",data=body),timeout=15) as r:require(json.load(r)["ok"] is True)
    except Exception:print("R37_TELEGRAM_UNCONFIRMED",flush=True)
def package(p,kernel,run,commit):
    source=(ROOT/"r37_auxiliary_proxy.py").read_text()
    source=source[:source.index('if __name__=="__main__":')]
    manifest=json.loads((ROOT/"r37_cancergov_manifest.json").read_text())
    code=source+"\ntry:\n    receipt=run("+repr(manifest)+")\n    receipt.update(run_id="+repr(run)+",source_commit="+repr(commit)+")\n    Path('/kaggle/working/R37_RECEIPT.json').write_text(json.dumps(receipt,allow_nan=False))\nexcept Exception:\n    raise RuntimeError('R37_SOURCE_OR_EXPERIMENT_GATE_BLOCKED') from None\n"
    compile(code,"runner.py","exec")
    (p/"runner.py").write_text(code)
    (p/"kernel-metadata.json").write_text(json.dumps({"id":kernel,"title":kernel.split("/")[1],"code_file":"runner.py","language":"python","kernel_type":"script","is_private":True,"enable_gpu":False,"enable_tpu":False,"enable_internet":True,"dataset_sources":[],"competition_sources":[],"kernel_sources":[],"model_sources":[]}))
def validate(p,run,commit):
    require(p.is_file() and not p.is_symlink() and p.stat().st_size<50000)
    a=json.loads(p.read_text())
    require(a["status"]=="AUXILIARY_CPU_PROXY_COMPLETE" and a["source_revision"]=="577bd37b96c02d1833b2c9eed2de9f96964e96cb" and a["run_id"]==run and a["source_commit"]==commit)
    require(a["risk_certificate"]=="ASSUMPTIONS_UNVERIFIED" and a["protected_test_read"] is False and a["historical_data_read"] is False and a["gpu_requested"] is False)
    require(len(a["split_counts"])==3 and all(s["rows"]==sum(s["transitions"]) and s["groups"]>=5 for s in a["split_counts"]))
    require(sum(s["rows"] for s in a["split_counts"])+a["excluded_duplicate_or_ambiguous_pairs"]==a["parsed_pairs"])
    n=a["split_counts"][2]["rows"]
    for m in a["holdout_routing"].values():
        require(m["n"]==n and m["emitted"]+m["abstained"]==n and m["accepted"]+m["revised"]==m["emitted"] and m["clean_n"]+m["wrong_n"]==n and 0<=m["introduced_errors"]<=m["clean_n"] and 0<=m["repaired"]<=m["wrong_n"] and 0<=m["incorrect_emitted"]<=m["emitted"])
def main():
    require(os.environ.get("GITHUB_RUN_ATTEMPT")=="1")
    c=config();kernel=c["dataset_source"].split("/")[0]+"/master-01f-r37-private-auxiliary"
    run=os.environ["GITHUB_RUN_ID"];commit=os.environ["GITHUB_SHA"]
    require(state(kernel)=="missing");notify("controller started")
    with tempfile.TemporaryDirectory() as tmp:
        package(Path(tmp),kernel,run,commit);cli("kernels","push","-p",tmp)
    notify("submission accepted")
    started=time.monotonic();running=False
    while time.monotonic()-started<2400:
        s=state(kernel)
        if s=="running" and not running:
            running=True;notify("Kaggle runtime RUNNING observed")
        if s=="complete":
            with tempfile.TemporaryDirectory() as tmp:
                cli("kernels","output",kernel,"-p",tmp,"--file-pattern","^R37_RECEIPT[.]json$")
                validate(Path(tmp)/"R37_RECEIPT.json",run,commit)
            print("R37_AUXILIARY_CPU_PROXY_RECEIPT_PASS",flush=True);notify("COMPLETE | auxiliary CPU proxy receipt verified | clinical validity not established");return
        require(s in ACTIVE or (s=="missing" and time.monotonic()-started<120))
        time.sleep(30)
    raise ValueError("MONITOR_TIMEOUT")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        from r37_auxiliary_proxy import validate_manifest
        validate_manifest(json.loads((ROOT/"r37_cancergov_manifest.json").read_text()))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);package(p,"owner/example","1","a"*40)
            m=json.loads((p/"kernel-metadata.json").read_text())
            require(m["is_private"] and m["enable_internet"] and not m["enable_gpu"] and not m["dataset_sources"])
        print("R37_PACKAGE_SYNTHETIC_PASS")
    elif not sys.argv[1:]:
        try:main()
        except Exception:
            notify("blocked or status uncertain | no automatic retry")
            raise SystemExit("R37_BLOCKED_NO_RETRY") from None
    else:raise SystemExit("invalid arguments")
