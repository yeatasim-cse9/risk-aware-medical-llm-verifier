"""One-shot, consent-gated R60 private Kaggle controller. Read-only preflight is separate."""
from __future__ import annotations
import argparse, contextlib, io, json, os, subprocess, tempfile, time, urllib.parse, urllib.request
from pathlib import Path
from build_r60_fda_pilot import build, KERNEL, DATASET
from r13h_model_gate import get_manifest
from kaggle_status import check, kernel_exists
from verify_r60_fda_pilot import verify

STAGE = "INIT"
TERMINAL = {"error", "failed", "cancelled", "cancelacknowledged", "canceled"}
ACTIVE = {"queued", "pending", "starting", "initializing", "running"}

def mark(stage):
    global STAGE
    STAGE = stage
    print("R60_CONTROLLER_STAGE=" + stage, flush=True)

def require(ok, code):
    if not ok:
        raise ValueError(code)

def notify(event):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat:
        print("R60_TELEGRAM_DELIVERY_UNCONFIGURED", flush=True)
        return
    try:
        data = urllib.parse.urlencode({"chat_id": chat, "text": "MASTER 01F-R60 | " + event}).encode()
        req = urllib.request.Request("https://api.telegram.org/bot" + token + "/sendMessage", data=data)
        with urllib.request.urlopen(req, timeout=15) as response:
            require(json.load(response).get("ok") is True, "TELEGRAM_REJECTED")
        print("R60_TELEGRAM_API_ACCEPTED", flush=True)
    except Exception:
        print("R60_TELEGRAM_DELIVERY_UNCONFIRMED", flush=True)

def command(args, timeout=180):
    env = {k: v for k, v in os.environ.items() if k not in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")}
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout, env=env)
    return result

def dataset_ready(strict):
    mark("DATASET_FILES")
    status = command(["datasets", "status", DATASET, "--format", "json"], timeout=120)
    files = command(["datasets", "files", DATASET, "--format", "json"], timeout=120)
    if status.returncode != 0 or files.returncode != 0:
        if strict:
            raise ValueError("PILOT_DATASET_NOT_READY")
        print("R60_DATASET_UPLOAD_PENDING", flush=True)
        return False
    try:
        rows = json.loads(files.stdout)
        require(isinstance(rows, list), "DATASET_FILE_LIST_SCHEMA")
        names = set()
        for row in rows:
            require(isinstance(row, dict), "DATASET_FILE_ROW")
            name = row.get("name") or row.get("fileName") or row.get("filename")
            require(isinstance(name, str), "DATASET_FILE_NAME")
            names.add(name)
        accepted = (
            names == {"R60_FDA_PILOT_INPUT.zip"}
            or names == {"contexts.json", "development_gold.json", "receipt.json", "README.txt"}
        )
        require(accepted, "DATASET_FILE_SET")
    except Exception:
        if strict:
            raise ValueError("PILOT_DATASET_FILE_MANIFEST_UNVERIFIED") from None
        print("R60_DATASET_FILE_MANIFEST_PENDING", flush=True)
        return False
    print("R60_PILOT_DATASET_FILES_PRESENT", flush=True)
    return True

def preflight(strict_dataset=False):
    mark("MODEL_METADATA")
    manifest = get_manifest()
    require(len(manifest) == len(__import__("r13h_model_gate").FILES), "MODEL_MANIFEST_COUNT")
    print("R60_MODEL_REVISION_AND_LICENSE_METADATA_PASS", flush=True)
    mark("KAGGLE_QUOTA_ENDPOINT")
    quota = command(["quota"], timeout=90)
    require(quota.returncode == 0, "KAGGLE_QUOTA_ENDPOINT_FAILED")
    print("R60_KAGGLE_QUOTA_ENDPOINT_OK_REMAINING_HOURS_REQUIRE_UI_CONFIRMATION", flush=True)
    mark("KERNEL_DUPLICATE_GUARD")
    require(not kernel_exists(KERNEL), "R60_KERNEL_ALREADY_EXISTS_NO_RESUBMIT")
    print("R60_PRIVATE_KERNEL_SLOT_FREE", flush=True)
    ready = dataset_ready(strict_dataset)
    mark("READ_ONLY_PREFLIGHT_PASS")
    return manifest, ready

def build_package():
    commit = os.environ.get("GITHUB_SHA", "")
    out = Path("build/r60-fda-pilot")
    metadata = build(commit, out)
    compile((out / "runner.py").read_text(encoding="utf-8"), "runner.py", "exec")
    require(metadata["is_private"] is True and metadata["enable_gpu"] is True
            and metadata["enable_tpu"] is False and metadata["enable_internet"] is True, "KERNEL_PRIVACY_GPU")
    require(metadata["dataset_sources"] == [DATASET] and metadata["model_sources"] == []
            and metadata["competition_sources"] == [] and metadata["kernel_sources"] == [], "KERNEL_INPUT_SCOPE")
    print("R60_PRIVATE_KERNEL_PACKAGE_PASS", flush=True)
    return out

def download_and_verify():
    mark("KAGGLE_OUTPUT_DOWNLOAD")
    with tempfile.TemporaryDirectory(prefix="r60-output-") as tmp:
        p = command(["kernels", "output", KERNEL, "-p", tmp,
                     "--file-pattern", "^R60_PILOT_(RECEIPT|GROUP_STATS)[.]json$"], timeout=300)
        require(p.returncode == 0, "KAGGLE_OUTPUT_DOWNLOAD_FAILED")
        state = verify(Path(tmp), os.environ.get("GITHUB_SHA"))
        print("R60_INDEPENDENT_AGGREGATE_VERIFICATION_PASS", flush=True)
        return state

def submit():
    require(os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "R60_NO_RETRY")
    require(os.environ.get("CONFIRM_ONE_GPU_RUN") == "true", "R60_GPU_CONSENT_REQUIRED")
    require(os.environ.get("CONFIRM_PRIVATE_DATASET_AND_QUOTA") == "true", "R60_PRIVATE_DATASET_AND_QUOTA_CONFIRMATION_REQUIRED")
    manifest, ready = preflight(strict_dataset=True)
    require(ready, "R60_DATASET_REQUIRED")
    package = build_package()
    notify("controller started | one private bounded submission")
    mark("ONE_SUBMISSION")
    p = command(["kernels", "push", "-p", str(package), "--accelerator", "NvidiaTeslaT4", "--timeout", "3600"], timeout=600)
    require(p.returncode == 0, "R60_SUBMISSION_FAILED_NO_RETRY")
    print("R60_KAGGLE_SUBMISSION_ACCEPTED", flush=True)
    notify("submission accepted | no automatic retry")
    start = time.monotonic()
    seen_running = False
    while time.monotonic() - start < 3900:
        state = check(KERNEL, "any")
        elapsed = time.monotonic() - start
        if state == "running" and not seen_running:
            seen_running = True
            notify("Kaggle runtime RUNNING observed")
        if state == "complete":
            mark("REMOTE_COMPLETE")
            download_and_verify()
            notify("Kaggle COMPLETE | aggregate receipt independently verified")
            return
        if state in TERMINAL:
            notify("Kaggle terminal failure | no retry | review status")
            raise ValueError("R60_TERMINAL_FAILURE_NO_RETRY")
        require(state in ACTIVE or (state == "missing" and elapsed < 120), "R60_UNKNOWN_REMOTE_STATE_NO_RETRY")
        time.sleep(30)
    notify("monitor deadline reached | no retry | review Kaggle status")
    raise ValueError("R60_MONITOR_DEADLINE_NO_RETRY")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("preflight", "prepare", "submit", "status", "verify"))
    op = parser.parse_args().operation
    try:
        if op == "preflight":
            preflight(strict_dataset=False)
        elif op == "prepare":
            build_package()
        elif op == "status":
            check(KERNEL, "any")
        elif op == "verify":
            require(check(KERNEL, "complete") == "complete", "R60_NOT_COMPLETE")
            download_and_verify()
        else:
            submit()
    except Exception:
        print("R60_CONTROLLER_BLOCKED_STAGE=" + STAGE, flush=True)
        if op == "submit":
            notify("controller blocked or failed | no retry | review Kaggle status")
        raise SystemExit("R60_CONTROLLER_BLOCKED_NO_RETRY") from None

if __name__ == "__main__":
    main()
