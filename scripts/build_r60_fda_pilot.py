"""Build one private Kaggle R60 pilot kernel; no data or model weights bundled."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "yeatasimbillah/fda-r60-qwen4b-pilot"
DATASET = "yeatasimbillah/fda-r60-pilot-data"
MARKER = '"__SOURCE_COMMIT__"'

def build(source_commit: str, directory: Path) -> dict:
    if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Exact lowercase 40-character Git SHA required")
    runner = (ROOT / "scripts" / "r60_fda_pilot_runner.py").read_text(encoding="utf-8")
    gate = (ROOT / "scripts" / "r13h_model_gate.py").read_text(encoding="utf-8")
    if runner.count(MARKER) != 1:
        raise ValueError("Expected exactly one source commit marker")
    runner = runner.replace(MARKER, json.dumps(source_commit))
    metadata = {
        "id": KERNEL,
        "title": "r60-fda-qwen4b-pilot",
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "runner.py").write_text(runner, encoding="utf-8")
    (directory / "r13h_model_gate.py").write_text(gate, encoding="utf-8")
    (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return metadata

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--commit", required=True)
    p.add_argument("--out", type=Path, default=Path("build/r60-fda-pilot"))
    a = p.parse_args()
    info = build(a.commit, a.out)
    print("R60_PRIVATE_KERNEL_PACKAGE_READY")
