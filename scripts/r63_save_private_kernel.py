"""R63 save-only private Kaggle kernel preparation. Never runs a notebook or allocates GPU."""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import (
    ApiGetDatasetRequest,
    ApiGetDatasetStatusRequest,
    ApiListDatasetFilesRequest,
)
from kaggle_status import kernel_exists

ROOT = Path(__file__).resolve().parents[1]
DATASET_OWNER = "yeatasimbillah"
DATASET_SLUG = "r61-qwen-pilot-inputs"
KERNEL = "yeatasimbillah/medical-llm-r61-qwen-pilot"
EXPECTED = {
    "R61_INPUT_MANIFEST.json": 1024,
    "README.txt": 1180,
    "contexts.json": 234527,
    "original_messages.json": 349727,
    "receipt.json": 705,
    "run_qwen_pilot.py": 14027,
}

def gate(ok, code):
    if not ok:
        raise RuntimeError(code)

def as_bool(value):
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")

def verify_dataset():
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        request = ApiGetDatasetRequest()
        request.owner_slug = DATASET_OWNER
        request.dataset_slug = DATASET_SLUG
        dataset = client.datasets.dataset_api_client.get_dataset(request)

        status_request = ApiGetDatasetStatusRequest()
        status_request.owner_slug = DATASET_OWNER
        status_request.dataset_slug = DATASET_SLUG
        status = client.datasets.dataset_api_client.get_dataset_status(status_request)

        files_request = ApiListDatasetFilesRequest()
        files_request.owner_slug = DATASET_OWNER
        files_request.dataset_slug = DATASET_SLUG
        files_request.dataset_version_number = dataset.current_version_number
        files_request.page_size = 100
        observed = {}
        page_token = ""
        while True:
            files_request.page_token = page_token
            response = client.datasets.dataset_api_client.list_dataset_files(files_request)
            for item in response.dataset_files:
                observed[item.name] = item.total_bytes
            page_token = response.next_page_token
            if not page_token:
                break

    gate(dataset.is_private is True, "R63_DATASET_NOT_PRIVATE")
    gate(status.status.name == "READY", "R63_DATASET_NOT_READY")
    gate(observed == EXPECTED, "R63_DATASET_FILE_MANIFEST_MISMATCH")
    print("R63_DATASET_PRIVATE=PASS")
    print("R63_DATASET_STATUS=READY")
    print("R63_DATASET_EXACT_FILE_SET_AND_SIZES=PASS")
    print("R63_REMOTE_BYTES_DOWNLOADED=0")

def run_cli(args, failure_code, timeout=300):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(failure_code)
    return p

def save_only():
    gate(bool(os.environ.get("KAGGLE_API_TOKEN")), "R63_KAGGLE_TOKEN_MISSING")
    verify_dataset()
    source = ROOT / "kernels" / "r63"
    metadata = json.loads((source / "kernel-metadata.json").read_text(encoding="utf-8"))
    gate(metadata.get("id") == KERNEL, "R63_KERNEL_SLUG_PIN_FAIL")
    gate(metadata.get("is_private") is True, "R63_KERNEL_PRIVACY_FAIL")
    gate(metadata.get("enable_gpu") is False, "R63_SAVE_ONLY_GPU_MUST_BE_DISABLED")
    gate(metadata.get("enable_internet") is True, "R63_KERNEL_INTERNET_REQUIRED")
    gate(metadata.get("dataset_sources") == [DATASET_OWNER + "/" + DATASET_SLUG], "R63_KERNEL_DATASET_SOURCE_FAIL")
    gate(metadata.get("code_file") == "R63_Qwen_Pilot.ipynb", "R63_KERNEL_CODE_FILE_FAIL")
    notebook = json.loads((source / metadata["code_file"]).read_text(encoding="utf-8"))
    code = "".join("".join(c.get("source", [])) for c in notebook["cells"] if c.get("cell_type") == "code")
    compile(code, metadata["code_file"], "exec")
    gate('R61_GPU_AUTHORIZED = "NO"' in code, "R63_KERNEL_AUTHORIZATION_DEFAULT_FAIL")
    with tempfile.TemporaryDirectory(prefix="r63-save-only-") as tmp:
        package = Path(tmp) / "package"
        package.mkdir()
        shutil.copy2(source / metadata["code_file"], package / metadata["code_file"])
        (package / "kernel-metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        if not kernel_exists(KERNEL):
            run_cli(
                ["kaggle", "kernels", "push", "-p", str(package), "--no-run"],
                "R63_KAGGLE_SAVE_ONLY_PUSH_FAILED",
                timeout=600,
            )
            print("R63_KERNEL_SAVE_ONLY=ACCEPTED")
        else:
            print("R63_KERNEL_ALREADY_SAVED=VERIFY_ONLY")
        verify_dir = Path(tmp) / "verify"
        verify_dir.mkdir()
        run_cli(
            ["kaggle", "kernels", "pull", KERNEL, "-p", str(verify_dir), "-m"],
            "R63_KAGGLE_KERNEL_READBACK_FAILED",
            timeout=300,
        )
        pulled_meta = json.loads((verify_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        print("R63_READBACK_ID=" + str(pulled_meta.get("id", "MISSING")))
        print("R63_READBACK_CODE_FILE=" + str(pulled_meta.get("code_file", "MISSING"))[:160])
        print("R63_READBACK_DATASET_SOURCE_COUNT=" + str(len(pulled_meta.get("dataset_sources", []))))
        gate(pulled_meta.get("id") == KERNEL, "R63_KERNEL_READBACK_ID_FAIL")
        gate(as_bool(pulled_meta.get("is_private")), "R63_KERNEL_READBACK_PRIVACY_FAIL")
        gate(not as_bool(pulled_meta.get("enable_gpu")), "R63_KERNEL_READBACK_GPU_NOT_DISABLED")
        gate(as_bool(pulled_meta.get("enable_internet")), "R63_KERNEL_READBACK_INTERNET_FAIL")
        gate(pulled_meta.get("dataset_sources") == [DATASET_OWNER + "/" + DATASET_SLUG], "R63_KERNEL_READBACK_DATASET_FAIL")
        code_file = pulled_meta.get("code_file")
        allowed_code_files = {"R63_Qwen_Pilot.ipynb", "medical-llm-r61-qwen-pilot.ipynb"}
        gate(code_file in allowed_code_files, "R63_KERNEL_READBACK_CODE_FAIL")
        gate((verify_dir / code_file).is_file(), "R63_KERNEL_READBACK_NOTEBOOK_MISSING")
        pulled_notebook = json.loads((verify_dir / code_file).read_text(encoding="utf-8"))
        pulled_code = "".join(
            "".join(cell.get("source", []))
            for cell in pulled_notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        gate('R61_GPU_AUTHORIZED = "NO"' in pulled_code, "R63_KERNEL_READBACK_AUTHORIZATION_DEFAULT_FAIL")
        gate('RUNNER_COMMIT = "e926e2eaf591c46bb7d8257cdea06baa3b3e8020"' in pulled_code, "R63_KERNEL_READBACK_RUNNER_COMMIT_FAIL")
        gate('RUNNER_GIT_BLOB_SHA1 = "55dd00bcc64acc93be617c49e93d9bd6ca76bc53"' in pulled_code, "R63_KERNEL_READBACK_RUNNER_BLOB_FAIL")
        print("R63_KERNEL_READBACK_NOTEBOOK_SOURCE=PASS")
        print("R63_KERNEL_READBACK=PASS")
        print("R63_KERNEL_PRIVATE=PASS")
        print("R63_KERNEL_GPU_DISABLED=PASS")
        print("R63_KERNEL_DATASET_SOURCE=PASS")
        print("R63_GPU_EXECUTION=NOT_PERFORMED")
        print("R63_GPU_QUOTA_CONSUMED=ZERO")

if __name__ == "__main__":
    try:
        save_only()
    except Exception as exc:
        code = str(exc)
        print("R63_SAVE_ONLY_BLOCKED=" + (code if code.startswith("R63_") else "INTEGRITY_OR_API_GATE"))
        raise SystemExit(1) from None
