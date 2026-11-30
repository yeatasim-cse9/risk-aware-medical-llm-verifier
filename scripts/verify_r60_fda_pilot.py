"""Independent aggregate verifier for a completed private R60 Kaggle pilot; no torch."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
from r60_fda_pilot_runner import (
    KERNEL, DATASET, REV, INPUT_HASHES, PILOT_GROUP_SHA, SHARDS,
    canonical, sha, metrics_from_group_stats,
)

def verify(root: Path, expected_commit: str | None = None) -> dict:
    receipts = list(root.rglob("R60_PILOT_RECEIPT.json"))
    groups = list(root.rglob("R60_PILOT_GROUP_STATS.json"))
    if len(receipts) != 1 or len(groups) != 1:
        raise ValueError("R60_OUTPUT_FILE_COUNT")
    rp, gp = receipts[0], groups[0]
    if rp.is_symlink() or gp.is_symlink() or rp.stat().st_size > 1_000_000 or gp.stat().st_size > 1_000_000:
        raise ValueError("R60_OUTPUT_FILE_SIZE")
    receipt = json.loads(rp.read_text(encoding="utf-8"))
    group_stats = json.loads(gp.read_text(encoding="utf-8"))
    if receipt.get("status") != "R60_PILOT_LLM_COMPLETE":
        raise ValueError("R60_TERMINAL_STATUS")
    source = receipt.get("source_commit")
    if not isinstance(source, str) or re.fullmatch(r"[0-9a-f]{40}", source) is None:
        raise ValueError("R60_SOURCE_SHA")
    if expected_commit is not None and source != expected_commit:
        raise ValueError("R60_SOURCE_MISMATCH")
    if receipt.get("kernel") != KERNEL or receipt.get("dataset") != DATASET:
        raise ValueError("R60_REMOTE_TARGET")
    if receipt.get("model") != "Qwen/Qwen3-4B-Instruct-2507" or receipt.get("model_revision") != REV:
        raise ValueError("R60_MODEL_PIN")
    if receipt.get("input_hashes") != INPUT_HASHES or receipt.get("pilot_group_sha256") != PILOT_GROUP_SHA:
        raise ValueError("R60_INPUT_PIN")
    if receipt.get("groups") != 64 or receipt.get("cases") != 256 or receipt.get("generation_calls") != 512:
        raise ValueError("R60_COUNTS")
    if receipt.get("model_weights_verified") is not True or receipt.get("tokenizer_preflight") is not True:
        raise ValueError("R60_MODEL_VERIFICATION")
    if receipt.get("raw_model_outputs_saved") is not False or receipt.get("protected_split_read") is not False:
        raise ValueError("R60_PRIVACY_FLAGS")
    if receipt.get("clinical_validation") is not False or receipt.get("clinical_correctness_claim") is not False:
        raise ValueError("R60_CLINICAL_FLAGS")
    if receipt.get("public_export_approved") is not False:
        raise ValueError("R60_EXPORT_FLAG")
    if type(receipt.get("gpu_count")) is not int or not 1 <= receipt["gpu_count"] <= 2:
        raise ValueError("R60_GPU_COUNT")
    if "T4" not in str(receipt.get("gpu_name", "")).upper():
        raise ValueError("R60_GPU_TYPE")
    if type(receipt.get("gpu_memory_bytes")) is not int or receipt["gpu_memory_bytes"] < 14 * 1024**3:
        raise ValueError("R60_GPU_MEMORY")
    if type(receipt.get("runtime_seconds")) not in (int, float) or not 0 < receipt["runtime_seconds"] <= 3600:
        raise ValueError("R60_RUNTIME")
    if type(receipt.get("max_input_tokens")) is not int or not 1 <= receipt["max_input_tokens"] <= 2048:
        raise ValueError("R60_INPUT_BUDGET")
    if type(receipt.get("max_new_tokens")) is not int or not 0 <= receipt["max_new_tokens"] <= 64:
        raise ValueError("R60_OUTPUT_BUDGET")
    manifest = receipt.get("model_manifest")
    if not isinstance(manifest, dict) or not set(SHARDS) <= set(manifest):
        raise ValueError("R60_MODEL_MANIFEST")
    for name, digest in SHARDS.items():
        if manifest[name].get("algorithm") != "sha256" or manifest[name].get("hash") != digest:
            raise ValueError("R60_MODEL_SHARD_PIN")
    if receipt.get("group_stats_sha256") != sha(gp.read_bytes()):
        raise ValueError("R60_GROUP_STATS_HASH")
    if not isinstance(receipt.get("output_fingerprint_sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", receipt["output_fingerprint_sha256"]) is None:
        raise ValueError("R60_OUTPUT_FINGERPRINT")
    if len(group_stats) != 64:
        raise ValueError("R60_GROUP_STATS_COUNT")
    ids = [x.get("group_id") for x in group_stats]
    if len(set(ids)) != 64 or sha(canonical(sorted(ids))) != PILOT_GROUP_SHA:
        raise ValueError("R60_GROUP_IDENTITY")
    replay_metrics, replay_transitions = metrics_from_group_stats(group_stats)
    if replay_metrics != receipt.get("metrics") or replay_transitions != receipt.get("answerable_transitions"):
        raise ValueError("R60_AGGREGATE_REPLAY")
    if receipt.get("max_original_input_tokens", 0) > receipt["max_input_tokens"]:
        raise ValueError("R60_TOKEN_RECONCILIATION")
    if receipt.get("max_revision_input_tokens", 0) > receipt["max_input_tokens"]:
        raise ValueError("R60_TOKEN_RECONCILIATION")
    print("R60_PRIVATE_GPU_RECEIPT_VERIFIED")
    print("R60_GROUP_AGGREGATE_REPLAY_PASS")
    print("R60_MODEL_AND_DATA_PINS_MATCHED")
    return receipt

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--expected-commit")
    a = p.parse_args()
    verify(a.directory, a.expected_commit)
