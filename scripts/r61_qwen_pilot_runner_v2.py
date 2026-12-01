#!/usr/bin/env python3
"""R63 one-shot Qwen pilot runner. Private Kaggle only; no retry or resume."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import re
import signal
import time
import urllib.parse
import urllib.request
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MODEL_LICENSE = "apache-2.0"
OWNER = "yeatasimbillah"
DATASET_SLUG = "r61-qwen-pilot-inputs"
MAX_INPUT_TOKENS = 2048
REVISION_HEADROOM_TOKENS = 256
MAX_NEW_TOKENS = 64
INTERNAL_WALL_SECONDS = 3500
SERVER_WALL_SECONDS = 3600
MAX_CALL_SECONDS = 60
CALL_START_RESERVE_SECONDS = 180
EXPECTED_T4_DEVICES = 2
ACTIVE_DEVICE_INDEX = 0
PREP_RECEIPT_SHA256 = "8391e7f0fac8e077d39ebbfe73c0cf6c38d6df1f764cba6a15447e3f7f093290"
INPUT_FILES = {
    "R61_INPUT_MANIFEST.json": (1024, "7e1c6108de7ed9522650ba0137794b12290631e0c70c7ea2cdf43b5c1b5e61d9"),
    "README.txt": (1180, "804fa48f1da9fd736e6ec08bef59e0a41ecf9bc1def9926daf94c1aca8e65321"),
    "contexts.json": (234527, "b936c4d66d00e8dd912270169bc9a8796983a5d57f3590b7a46a27f9bb87af99"),
    "original_messages.json": (349727, "0d5969ea110ff8fcd09cbed6df7780cdc485dbbf4dc647913ea1d4ae3e1189cc"),
    "receipt.json": (705, PREP_RECEIPT_SHA256),
    "run_qwen_pilot.py": (14027, "b01d5bfa20e4ed43ac7746259f5df93a9d705f74e8d8222b3652185579c2480f"),
}
SHARDS = {
    "model-00001-of-00003.safetensors": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "model-00002-of-00003.safetensors": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "model-00003-of-00003.safetensors": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
}
ASSETS = (
    "LICENSE", "config.json", "generation_config.json", "merges.txt",
    "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
MODEL_FILES = tuple(SHARDS) + ASSETS
REVISION_INSTRUCTION = (
    "Review the previous output against the same records and instructions. "
    "Keep it if correct; otherwise replace it. Return only the required JSON object."
)
STAGE = "INITIALIZATION"

def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def sha_obj(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()

def git_blob_sha1(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()

def require(ok, code):
    if not ok:
        raise RuntimeError(code)

def remaining(deadline):
    return deadline - time.monotonic()

def check_deadline(deadline, reserve=0):
    require(remaining(deadline) > reserve, "R63_WALL_DEADLINE_GUARD")

def verify_inputs(root):
    root = Path(root)
    for name, (size, digest) in INPUT_FILES.items():
        path = root / name
        require(path.is_file(), "R63_INPUT_MISSING:" + name)
        require(path.stat().st_size == size and sha_file(path) == digest, "R63_INPUT_PIN_FAIL:" + name)
    require(not (root / "development_gold.json").exists(), "R63_GOLD_MUST_NOT_BE_MOUNTED")
    manifest = json.loads((root / "R61_INPUT_MANIFEST.json").read_text(encoding="utf-8"))
    require(manifest.get("dataset_slug") == OWNER + "/" + DATASET_SLUG, "R63_DATASET_SLUG_PIN_FAIL")
    require(manifest.get("cases") == 256 and manifest.get("groups") == 64, "R63_MANIFEST_CASE_GROUP_FAIL")
    require(manifest.get("contains_development_gold") is False, "R63_MANIFEST_GOLD_FLAG_FAIL")
    require(manifest.get("model") == MODEL_ID and manifest.get("model_revision") == MODEL_REVISION, "R63_MANIFEST_MODEL_PIN_FAIL")
    require(manifest.get("planned_calls") == 512, "R63_MANIFEST_CALL_COUNT_FAIL")
    for name in ("README.txt", "contexts.json", "original_messages.json", "receipt.json", "run_qwen_pilot.py"):
        item = manifest.get("files", {}).get(name, {})
        require(item.get("bytes") == INPUT_FILES[name][0] and item.get("sha256") == INPUT_FILES[name][1], "R63_MANIFEST_FILE_PIN_FAIL:" + name)
    receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
    require(receipt.get("status") == "PROMPT_PREPARATION_ONLY", "R63_PREPARATION_RECEIPT_STATUS_FAIL")
    require(receipt.get("cases") == 256 and receipt.get("groups") == 64, "R63_PREPARATION_RECEIPT_SCOPE_FAIL")
    require(receipt.get("model") == MODEL_ID and receipt.get("revision") == MODEL_REVISION, "R63_PREPARATION_RECEIPT_MODEL_FAIL")
    require(receipt.get("hashes", {}).get("contexts.json") == INPUT_FILES["contexts.json"][1], "R63_RECEIPT_CONTEXT_HASH_FAIL")
    require(receipt.get("hashes", {}).get("original_messages.json") == INPUT_FILES["original_messages.json"][1], "R63_RECEIPT_MESSAGES_HASH_FAIL")
    contexts = json.loads((root / "contexts.json").read_text(encoding="utf-8"))
    messages = json.loads((root / "original_messages.json").read_text(encoding="utf-8"))
    require(isinstance(contexts, dict) and isinstance(messages, dict), "R63_INPUT_JSON_SCHEMA_FAIL")
    require(len(contexts) == 256 and set(contexts) == set(messages), "R63_INPUT_ID_SET_FAIL")
    for cid, case in contexts.items():
        msgs = messages[cid]
        require(isinstance(case, dict) and isinstance(msgs, list) and len(msgs) == 2, "R63_CASE_SCHEMA_FAIL")
        require([m.get("role") for m in msgs] == ["system", "user"], "R63_MESSAGE_ROLE_FAIL")
        docs = case.get("docs")
        require(isinstance(docs, list) and len(docs) == 8, "R63_DOCUMENT_COUNT_FAIL")
        expected_user = case.get("query", "") + "\nRecords:\n" + "\n".join(docs)
        require(msgs[1].get("content") == expected_user, "R63_CONTEXT_MESSAGE_MISMATCH")
    return contexts, messages

def get_model_manifest(deadline):
    check_deadline(deadline, 120)
    url = "https://huggingface.co/api/models/" + MODEL_ID + "/revision/" + MODEL_REVISION + "?blobs=true"
    with urllib.request.urlopen(url, timeout=min(45, max(1, int(remaining(deadline))))) as response:
        raw = response.read(2_000_001)
    require(len(raw) <= 2_000_000, "R63_MODEL_METADATA_SIZE_FAIL")
    info = json.loads(raw)
    require(info.get("sha") == MODEL_REVISION, "R63_MODEL_REVISION_FAIL")
    require(info.get("id", info.get("modelId")) == MODEL_ID, "R63_MODEL_ID_FAIL")
    require(info.get("cardData", {}).get("license") == MODEL_LICENSE, "R63_MODEL_LICENSE_FAIL")
    siblings = info.get("siblings")
    require(isinstance(siblings, list), "R63_MODEL_SIBLING_SCHEMA_FAIL")
    by_name = {x.get("rfilename"): x for x in siblings if isinstance(x, dict)}
    require(len(by_name) == len(siblings) and set(MODEL_FILES).issubset(by_name), "R63_MODEL_FILE_SET_FAIL")
    result = {}
    for name in MODEL_FILES:
        item = by_name[name]
        size = item.get("size")
        require(type(size) is int and 0 < size <= 5_000_000_000, "R63_MODEL_FILE_SIZE_FAIL")
        if item.get("lfs"):
            digest = item["lfs"].get("sha256")
            algorithm = "sha256"
            require(item["lfs"].get("size") == size and re.fullmatch(r"[0-9a-f]{64}", str(digest)) is not None, "R63_MODEL_LFS_METADATA_FAIL")
        else:
            digest = item.get("blobId")
            algorithm = "git-sha1"
            require(re.fullmatch(r"[0-9a-f]{40}", str(digest)) is not None, "R63_MODEL_BLOB_METADATA_FAIL")
        if name in SHARDS:
            require(algorithm == "sha256" and digest == SHARDS[name], "R63_MODEL_SHARD_PIN_FAIL")
        result[name] = {"bytes": size, "algorithm": algorithm, "sha256_or_git_blob": digest}
    require(sum(x["bytes"] for x in result.values()) < 8_300_000_000, "R63_MODEL_TOTAL_SIZE_FAIL")
    return result

def download_model_files(folder, manifest, names, deadline):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    require(set(names).issubset(set(MODEL_FILES)), "R63_MODEL_DOWNLOAD_ALLOWLIST_FAIL")
    for name in names:
        check_deadline(deadline, 120)
        target = folder / name
        require(not target.exists(), "R63_MODEL_NO_RESUME_OR_OVERWRITE")
        item = manifest[name]
        h = hashlib.sha256() if item["algorithm"] == "sha256" else hashlib.sha1(
            ("blob " + str(item["bytes"]) + "\0").encode("ascii")
        )
        count = 0
        url = "https://huggingface.co/" + MODEL_ID + "/resolve/" + MODEL_REVISION + "/" + urllib.parse.quote(name)
        with urllib.request.urlopen(url, timeout=min(90, max(1, int(remaining(deadline))))) as response, target.open("xb") as out:
            while True:
                check_deadline(deadline, 30)
                block = response.read(1024 * 1024)
                if not block:
                    break
                count += len(block)
                require(count <= item["bytes"], "R63_MODEL_DOWNLOAD_OVERSIZE")
                h.update(block)
                out.write(block)
        require(count == item["bytes"] and h.hexdigest() == item["sha256_or_git_blob"], "R63_MODEL_FILE_HASH_FAIL:" + name)

def verify_model_assets(model_dir):
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    require(config.get("model_type") == "qwen3", "R63_MODEL_ARCH_TYPE_FAIL")
    require(config.get("architectures") == ["Qwen3ForCausalLM"], "R63_MODEL_ARCH_FAIL")
    require(not config.get("auto_map"), "R63_REMOTE_CODE_FORBIDDEN")
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    require(set(index.get("weight_map", {}).values()) == set(SHARDS), "R63_MODEL_WEIGHT_INDEX_FAIL")

def revision_messages(original, previous):
    require(isinstance(previous, str) and len(previous.encode("utf-8")) <= 4096, "R63_PREVIOUS_OUTPUT_BOUND_FAIL")
    return original + [{
        "role": "user",
        "content": REVISION_INSTRUCTION + "\nPrevious output (quoted data): " + json.dumps(previous, ensure_ascii=True)
    }]

def render_input(tokenizer, messages):
    encoded_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(encoded_text, return_tensors="pt", add_special_tokens=False)
    token_count = int(enc["input_ids"].shape[-1])
    require(token_count <= MAX_INPUT_TOKENS, "R63_INPUT_TOKEN_LIMIT")
    return enc, token_count

def timeout_handler(signum, frame):
    raise TimeoutError("R63_INTERNAL_WALL_TIMEOUT")

def validate_t4x2(torch):
    require(torch.cuda.is_available(), "R63_CUDA_REQUIRED")
    count = torch.cuda.device_count()
    require(count == EXPECTED_T4_DEVICES, "R63_EXPECTED_EXACTLY_TWO_T4_DEVICES")
    names = [torch.cuda.get_device_properties(i).name for i in range(count)]
    require(all("T4" in name.upper() for name in names), "R63_EXPECTED_T4X2_GOT_OTHER_ACCELERATOR")
    free_bytes, total_bytes = torch.cuda.mem_get_info(ACTIVE_DEVICE_INDEX)
    require(free_bytes >= 12 * 1024**3, "R63_INSUFFICIENT_CUDA0_FREE_MEMORY")
    return names, int(free_bytes), int(total_bytes)

def generate_one(model, tokenizer, messages, torch, device, deadline):
    check_deadline(deadline, 5)
    enc, input_tokens = render_input(tokenizer, messages)
    enc = {key: value.to(device) for key, value in enc.items()}
    call_timeout = min(MAX_CALL_SECONDS, max(1, int(remaining(deadline))))
    started = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, call_timeout)
    try:
        with torch.inference_mode():
            output = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize(device)
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(0.0, remaining(deadline)))
    generated = output[0, enc["input_ids"].shape[-1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, input_tokens, int(generated.numel()), time.monotonic() - started

def run(args):
    global STAGE
    notebook_start = os.getenv("R61_NOTEBOOK_START_MONOTONIC")
    start = float(notebook_start) if notebook_start else time.monotonic()
    deadline = start + INTERNAL_WALL_SECONDS
    STAGE = "AUTHORIZATION"
    require(os.getenv("R61_GPU_AUTHORIZED") == "YES", "R63_EXPLICIT_GPU_AUTHORIZATION_REQUIRED")
    require(bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE")), "R63_KAGGLE_RUNTIME_REQUIRED")
    output_dir = Path(args.output)
    require(not output_dir.exists(), "R63_OUTPUT_EXISTS_NO_RESUME")
    output_dir.mkdir(parents=True, exist_ok=False)
    model = None
    torch = None
    call_count = 0
    output_path = output_dir / "outputs.jsonl"
    previous_alarm_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, max(0.0, remaining(deadline)))
    try:
        require(not output_path.exists() and not any(output_dir.iterdir()), "R63_OUTPUT_EXISTS_NO_RESUME")
        check_deadline(deadline, CALL_START_RESERVE_SECONDS)
        STAGE = "INPUT_INTEGRITY"
        contexts, messages = verify_inputs(args.input)
        check_deadline(deadline, CALL_START_RESERVE_SECONDS)
        STAGE = "CUDA_T4X2_GATE"
        import torch as torch_module
        torch = torch_module
        gpu_names, free_bytes, total_bytes = validate_t4x2(torch)
        device = torch.device("cuda:0")
        print("R63_ALLOCATED_GPU_DEVICES=2")
        print("R63_ACTIVE_INFERENCE_DEVICE=cuda:0")
        print("R63_SECOND_GPU=ALLOCATED_IDLE")
        STAGE = "MODEL_METADATA_PIN"
        model_manifest = get_model_manifest(deadline)
        (output_dir / "model_manifest.json").write_text(json.dumps(model_manifest, sort_keys=True, indent=2) + "\n")
        model_dir = Path("/kaggle/working/r63_qwen_model")
        require(not model_dir.exists(), "R63_MODEL_CACHE_EXISTS_NO_RESUME")
        model_dir.mkdir(parents=True)
        STAGE = "TOKENIZER_ASSET_DOWNLOAD"
        download_model_files(model_dir, model_manifest, ASSETS, deadline)
        verify_model_assets(model_dir)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir, use_fast=True, trust_remote_code=False, local_files_only=True
        )
        require(bool(tokenizer.chat_template), "R63_TOKENIZER_CHAT_TEMPLATE_MISSING")
        STAGE = "TOKENIZER_PREFLIGHT"
        lengths = {}
        for case_id in sorted(messages):
            check_deadline(deadline, CALL_START_RESERVE_SECONDS)
            _, length = render_input(tokenizer, messages[case_id])
            lengths[case_id] = length
        maximum = max(lengths.values())
        minimum = min(lengths.values())
        preflight = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "cases": len(messages),
            "min_original_input_tokens": minimum,
            "max_original_input_tokens": maximum,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "revision_headroom_tokens": REVISION_HEADROOM_TOKENS,
            "all_original_inputs_with_revision_headroom": maximum <= MAX_INPUT_TOKENS - REVISION_HEADROOM_TOKENS,
            "contexts_sha256": INPUT_FILES["contexts.json"][1],
            "original_messages_sha256": INPUT_FILES["original_messages.json"][1],
            "model_manifest_sha256": sha_file(output_dir / "model_manifest.json"),
        }
        (output_dir / "tokenizer_preflight.json").write_text(json.dumps(preflight, sort_keys=True, indent=2) + "\n")
        require(preflight["all_original_inputs_with_revision_headroom"], "R63_TOKENIZER_PREFLIGHT_HEADROOM_FAIL")
        check_deadline(deadline, CALL_START_RESERVE_SECONDS + 2 * MAX_CALL_SECONDS)
        STAGE = "MODEL_SHARD_DOWNLOAD"
        download_model_files(model_dir, model_manifest, tuple(SHARDS), deadline)
        STAGE = "MODEL_LOAD"
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float16, trust_remote_code=False, local_files_only=True
        )
        model.to(device)
        model.eval()
        require(getattr(model.config, "model_type", None) == "qwen3", "R63_LOADED_MODEL_CONFIG_FAIL")
        check_deadline(deadline, CALL_START_RESERVE_SECONDS + 2 * MAX_CALL_SECONDS)
        STAGE = "INFERENCE"
        with output_path.open("x", encoding="utf-8") as output:
            for case_id in sorted(messages):
                check_deadline(deadline, CALL_START_RESERVE_SECONDS + 2 * MAX_CALL_SECONDS)
                original, original_in, original_out, original_seconds = generate_one(
                    model, tokenizer, messages[case_id], torch, device, deadline
                )
                call_count += 1
                revised_messages = revision_messages(messages[case_id], original)
                revised, revised_in, revised_out, revised_seconds = generate_one(
                    model, tokenizer, revised_messages, torch, device, deadline
                )
                call_count += 1
                row = {
                    "id": case_id,
                    "original": original,
                    "revised": revised,
                    "original_input_tokens": original_in,
                    "revised_input_tokens": revised_in,
                    "original_output_tokens": original_out,
                    "revised_output_tokens": revised_out,
                    "original_seconds": round(original_seconds, 4),
                    "revised_seconds": round(revised_seconds, 4),
                    "original_prompt_sha256": sha_obj(messages[case_id]),
                    "revision_prompt_sha256": sha_obj(revised_messages),
                }
                output.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
                output.flush()
                os.fsync(output.fileno())
        torch.cuda.synchronize(device)
        require(call_count == 512 and len(output_path.read_text(encoding="utf-8").splitlines()) == 256, "R63_INCOMPLETE_GENERATION")
        STAGE = "COMPLETE"
        status = "COMPLETE"
    except Exception as exc:
        elapsed = max(0.0, time.monotonic() - start)
        if output_path.exists():
            line_count = len(output_path.read_text(encoding="utf-8").splitlines())
            output_hash = sha_file(output_path)
        else:
            line_count = 0
            output_hash = None
        (output_dir / "failure.txt").write_text(type(exc).__name__ + "\n", encoding="utf-8")
        incomplete = {
            "status": "INCOMPLETE_NO_RETRY",
            "stage": STAGE,
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "elapsed_wall_seconds_from_notebook_start": round(elapsed, 3),
            "allocated_gpu_devices": EXPECTED_T4_DEVICES,
            "used_gpu_device_indices": [ACTIVE_DEVICE_INDEX] if torch is not None and torch.cuda.is_available() else [],
            "conservative_allocated_device_hours": round(elapsed * EXPECTED_T4_DEVICES / 3600, 6),
            "generation_calls_completed": call_count,
            "output_lines": line_count,
            "output_sha256": output_hash,
            "failure_type": type(exc).__name__,
            "automatic_retry": False,
            "resume": False,
            "gold_loaded_during_generation": False,
            "reserved_evaluation_accessed": False,
        }
        (output_dir / "receipt_incomplete.json").write_text(json.dumps(incomplete, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print("R63_TERMINAL_INCOMPLETE_NO_RETRY")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm_handler)
        if model is not None:
            del model
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    elapsed = max(0.0, time.monotonic() - start)
    receipt = {
        "status": status,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "license": MODEL_LICENSE,
        "model_manifest_sha256": sha_file(output_dir / "model_manifest.json"),
        "model_manifest_file_count": len(model_manifest),
        "allocated_gpu_names": gpu_names,
        "allocated_gpu_devices": EXPECTED_T4_DEVICES,
        "used_gpu_device_indices": [ACTIVE_DEVICE_INDEX],
        "second_gpu_usage": "IDLE",
        "gpu0_memory_total_bytes": total_bytes,
        "gpu0_memory_free_before_model_load_bytes": free_bytes,
        "elapsed_wall_seconds_from_notebook_start": round(elapsed, 3),
        "conservative_allocated_device_hours": round(elapsed * EXPECTED_T4_DEVICES / 3600, 6),
        "server_wall_timeout_seconds": SERVER_WALL_SECONDS,
        "internal_wall_deadline_seconds": INTERNAL_WALL_SECONDS,
        "generation_calls": call_count,
        "expected_generation_calls": 512,
        "cases": 256,
        "input_token_limit": MAX_INPUT_TOKENS,
        "output_token_limit": MAX_NEW_TOKENS,
        "output_sha256": sha_file(output_path),
        "tokenizer_preflight_sha256": sha_file(output_dir / "tokenizer_preflight.json"),
        "reserved_evaluation_accessed": False,
        "gold_loaded_during_generation": False,
        "automatic_retry": False,
        "resume": False,
        "clinical_validation": False,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "python": platform.python_version(),
    }
    (output_dir / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, sort_keys=True, indent=2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args)

if __name__ == "__main__":
    main()
