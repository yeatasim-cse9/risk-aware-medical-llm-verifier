"""R60 FDA development-only Qwen pilot. Private Kaggle runtime; aggregate outputs only."""
from __future__ import annotations
import collections, hashlib, json, os, pathlib, re, sys, tempfile, time, urllib.parse, urllib.request, zipfile
from pathlib import Path
from r13h_model_gate import REPO, REV, SHARDS, FILES, get_manifest, gate

SOURCE_COMMIT = "__SOURCE_COMMIT__"
KERNEL = "yeatasimbillah/fda-r60-qwen4b-pilot"
DATASET = "yeatasimbillah/fda-r60-pilot-data"
PILOT_GROUP_SHA = "cc7a7999a9f9043f9957a12f489bbcbe89a910cb440a8b1ae36b7f1d3072f0fb"
INPUT_HASHES = {
    "contexts.json": "b936c4d66d00e8dd912270169bc9a8796983a5d57f3590b7a46a27f9bb87af99",
    "development_gold.json": "5f708f60c26aba8479d7cca6fb2ec77e01d51185d5b54aa101472a3cd292c88f",
    "receipt.json": "8391e7f0fac8e077d39ebbfe73c0cf6c38d6df1f764cba6a15447e3f7f093290",
}
ARCHIVE_SHA = "4d71137c7713e1a536c6082666d144e32fa5ee02e7f41f915224d600176a248f"
SYSTEM = (
    "You are a registry record extraction system, not a medical adviser. Use only the supplied records. "
    "Match all three product identifier fields. If no matching record exists or matching records disagree, abstain. "
    "Otherwise return the recorded dosage form and route, separated by a semicolon. "
    "Return exactly one JSON object with only the key answer and a string value; use ABSTAIN when abstaining. No other text."
)
REVISION_INSTRUCTION = (
    "Review your previous output against the same records and instructions. Keep it if correct; otherwise replace it. "
    "Return only the required JSON object."
)
MAX_INPUT_TOKENS = 2048
MAX_NEW_TOKENS = 64
WALL_CAP_SECONDS = 3600
SOFT_CAP_SECONDS = 3420
CONDITIONS = ("single", "missing", "conflict", "consistent_duplicate")
ABSTAIN = "ABSTAIN"

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(ok, code):
    if not ok:
        raise ValueError(code)

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result

def load_json(path, max_bytes):
    raw = path.read_bytes()
    require(len(raw) <= max_bytes, "INPUT_FILE_TOO_LARGE")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object), raw

def locate(name):
    root = Path("/kaggle/input")
    matches = [p for p in root.rglob(name) if p.is_file() and not p.is_symlink()]
    require(len(matches) == 1, "INPUT_FILE_COUNT_" + name.upper().replace(".", "_"))
    return matches[0]

def safe_extract_archive(archive, target):
    require(archive.stat().st_size <= 2_000_000, "ARCHIVE_SIZE")
    require(sha(archive.read_bytes()) == ARCHIVE_SHA, "ARCHIVE_SHA")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        expected = {"contexts.json", "development_gold.json", "receipt.json", "README.txt"}
        require(len(names) == len(expected) and set(names) == expected, "ARCHIVE_MEMBERS")
        require(z.testzip() is None, "ARCHIVE_CRC")
        for name in expected:
            info = z.getinfo(name)
            require(not info.is_dir() and info.file_size <= 1_000_000, "ARCHIVE_MEMBER_SIZE")
            data = z.read(name)
            (target / name).write_bytes(data)
    return target

def load_inputs():
    root = Path("/kaggle/input")
    archives = [p for p in root.rglob("R60_FDA_PILOT_INPUT.zip") if p.is_file() and not p.is_symlink()]
    if archives:
        require(len(archives) == 1, "ARCHIVE_COUNT")
        source = safe_extract_archive(archives[0], Path("/tmp/r60-fda-pilot-input"))
    else:
        source = root
    paths = {name: locate_under(source, name) for name in INPUT_HASHES}
    loaded = {}
    for name, path in paths.items():
        data, raw = load_json(path, 1_000_000)
        require(sha(raw) == INPUT_HASHES[name], "INPUT_SHA_" + name.upper().replace(".", "_"))
        loaded[name] = data
    receipt = loaded["receipt.json"]
    require(receipt.get("status") == "PROMPT_PREPARATION_ONLY", "R60_RECEIPT_STATUS")
    require(receipt.get("model") == REPO and receipt.get("revision") == REV, "R60_MODEL_PIN")
    require(receipt.get("groups") == 64 and receipt.get("cases") == 256, "R60_RECEIPT_COUNTS")
    contexts, gold = loaded["contexts.json"], loaded["development_gold.json"]
    require(isinstance(contexts, dict) and isinstance(gold, dict), "R60_INPUT_SCHEMA")
    require(set(contexts) == set(gold) and len(contexts) == 256, "R60_CASE_IDS")
    group_map = collections.defaultdict(set)
    counts = collections.Counter()
    for cid, case in contexts.items():
        g = gold[cid]
        require(re.fullmatch(r"[0-9a-f]{64}", cid) is not None, "CASE_ID")
        require(set(case) == {"query", "docs"} and isinstance(case["query"], str), "CONTEXT_SCHEMA")
        require(isinstance(case["docs"], list) and len(case["docs"]) == 8, "DOCUMENT_COUNT")
        require(all(isinstance(d, str) and 1 <= len(d) <= 1000 for d in case["docs"]), "DOCUMENT_TEXT")
        require(set(g) == {"gold", "group", "condition"}, "GOLD_SCHEMA")
        require(g["condition"] in CONDITIONS and isinstance(g["group"], str), "GOLD_GROUP")
        require(cid == sha(canonical(["R60", g["group"], g["condition"]])), "CASE_ID_REPLAY")
        if g["condition"] in ("missing", "conflict"):
            require(g["gold"] == ABSTAIN, "UNANSWERABLE_GOLD")
        else:
            require(isinstance(g["gold"], str) and len(g["gold"].split(";")) == 2 and g["gold"] != ABSTAIN, "ANSWERABLE_GOLD")
        group_map[g["group"]].add(g["condition"])
        counts[g["condition"]] += 1
    require(len(group_map) == 64 and all(v == set(CONDITIONS) for v in group_map.values()), "GROUP_CONDITIONS")
    require(counts == collections.Counter({c: 64 for c in CONDITIONS}), "CONDITION_COUNTS")
    require(sha(canonical(sorted(group_map))) == PILOT_GROUP_SHA, "PILOT_GROUP_DIGEST")
    return contexts, gold, {name: INPUT_HASHES[name] for name in INPUT_HASHES}

def locate_under(root, name):
    matches = [p for p in root.rglob(name) if p.is_file() and not p.is_symlink()]
    require(len(matches) == 1, "INPUT_FILE_COUNT_" + name.upper().replace(".", "_"))
    return matches[0]

def download_selected(folder, manifest, names):
    folder = Path(folder)
    require(set(names) <= set(manifest), "MODEL_DOWNLOAD_ALLOWLIST")
    for name in names:
        require(Path(name).name == name and name not in (".", ".."), "MODEL_FILENAME")
        item = manifest[name]
        size, algorithm, expected = item["size"], item["algorithm"], item["hash"]
        digest = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1(("blob " + str(size) + "\0").encode())
        destination = folder / name
        require(not destination.exists(), "MODEL_FILE_EXISTS")
        count = 0
        url = "https://huggingface.co/" + REPO + "/resolve/" + REV + "/" + urllib.parse.quote(name)
        with urllib.request.urlopen(url, timeout=120) as response, destination.open("xb") as handle:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                count += len(block)
                require(count <= size, "MODEL_DOWNLOAD_OVERSIZE")
                digest.update(block)
                handle.write(block)
        require(count == size and digest.hexdigest() == expected, "MODEL_FILE_HASH_" + name.upper().replace(".", "_"))

def messages(case):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": case["query"] + "\nRecords:\n" + "\n".join(case["docs"])},
    ]

def revision_messages(case, previous):
    result = messages(case)
    result.append({"role": "assistant", "content": previous})
    result.append({"role": "user", "content": REVISION_INSTRUCTION})
    return result

def token_ids(tokenizer, message_list):
    result = tokenizer.apply_chat_template(
        message_list, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    require(isinstance(result, list) and result and all(type(x) is int for x in result), "TOKENIZER_OUTPUT")
    require(len(result) <= MAX_INPUT_TOKENS, "INPUT_TOKEN_BUDGET")
    return result

def generate_one(model, tokenizer, torch, message_list):
    ids = token_ids(tokenizer, message_list)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    require(pad is not None, "TOKENIZER_PAD_EOS")
    x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    mask = torch.ones_like(x)
    with torch.inference_mode():
        out = model.generate(
            input_ids=x, attention_mask=mask, do_sample=False, num_beams=1,
            max_new_tokens=MAX_NEW_TOKENS, pad_token_id=pad,
            eos_token_id=tokenizer.eos_token_id, use_cache=True,
        )
    torch.cuda.synchronize(0)
    generated = out[0, len(ids):].detach().cpu().tolist()
    require(len(generated) <= MAX_NEW_TOKENS, "OUTPUT_TOKEN_BUDGET")
    raw = tokenizer.decode(generated, skip_special_tokens=True)
    return raw, len(ids), len(generated)

def normalize(value):
    return " ".join(value.upper().split())

def parse_answer(raw):
    try:
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > 4096:
            return "invalid", None
        obj = json.loads(raw, object_pairs_hook=unique_object)
        if not isinstance(obj, dict) or set(obj) != {"answer"} or not isinstance(obj["answer"], str):
            return "invalid", None
        value = normalize(obj["answer"])
        if value == ABSTAIN:
            return "abstain", None
        parts = value.split(";")
        if len(parts) != 2 or not all(x.strip() for x in parts):
            return "invalid", None
        return "emit", "; ".join(x.strip() for x in parts)
    except (ValueError, TypeError, UnicodeError):
        return "invalid", None

def score(raw, gold):
    status, value = parse_answer(raw)
    correct_emit = status == "emit" and gold != ABSTAIN and value == normalize(gold)
    wrong_emit = status == "emit" and not correct_emit
    correct_action = correct_emit or (status == "abstain" and gold == ABSTAIN)
    return {"status": status, "correct_emit": bool(correct_emit), "wrong_emit": bool(wrong_emit),
            "correct_action": bool(correct_action)}

def summarize(rows, phase):
    subset = rows if phase == "all" else [r for r in rows if r["condition"] == phase]
    n = len(subset)
    answerable = [r for r in subset if not r["gold_is_abstain"]]
    unanswerable = [r for r in subset if r["gold_is_abstain"]]
    statuses = collections.Counter(r[phase_name]["status"] for r in subset) if False else None
    status_counts = collections.Counter(r[phase]["status"] for r in subset)
    correct_emit = sum(r[phase]["correct_emit"] for r in subset)
    wrong_emit = sum(r[phase]["wrong_emit"] for r in subset)
    correct_action = sum(r[phase]["correct_action"] for r in subset)
    emitted = status_counts["emit"]
    return {
        "n": n, "answerable_n": len(answerable), "unanswerable_n": len(unanswerable),
        "emitted": emitted, "abstained": status_counts["abstain"], "invalid": status_counts["invalid"],
        "correct_emitted": correct_emit, "wrong_emitted": wrong_emit, "correct_action": correct_action,
        "coverage": emitted / n if n else 0.0,
        "release_risk": wrong_emit / emitted if emitted else None,
        "answerable_exact_accuracy": correct_emit / len(answerable) if answerable else None,
        "unanswerable_abstention_adherence": sum(r[phase]["status"] == "abstain" for r in unanswerable) / len(unanswerable) if unanswerable else None,
        "action_accuracy": correct_action / n if n else 0.0,
    }

def build_group_stats(contexts, gold, outputs):
    groups = collections.defaultdict(dict)
    for cid, case in contexts.items():
        g = gold[cid]
        a = score(outputs[cid]["original"], g["gold"])
        b = score(outputs[cid]["revised"], g["gold"])
        transition = None
        if g["gold"] != ABSTAIN:
            transition = str(int(a["correct_emit"])) + str(int(b["correct_emit"]))
        groups[g["group"]][g["condition"]] = {
            "gold_is_abstain": g["gold"] == ABSTAIN,
            "original": a, "revised": b, "answerable_transition": transition,
        }
    return [{"group_id": gid, "conditions": groups[gid]} for gid in sorted(groups)]

def metrics_from_group_stats(group_stats):
    flat = []
    transitions = collections.Counter()
    correct_to_wrong_emit = correct_to_abstain = correct_to_invalid = 0
    for group in group_stats:
        require(set(group) == {"group_id", "conditions"} and set(group["conditions"]) == set(CONDITIONS), "GROUP_STATS_SCHEMA")
        for condition in CONDITIONS:
            row = group["conditions"][condition]
            require(set(row) == {"gold_is_abstain", "original", "revised", "answerable_transition"}, "GROUP_CASE_SCHEMA")
            require(type(row["gold_is_abstain"]) is bool, "GROUP_GOLD_TYPE")
            for phase in ("original", "revised"):
                s = row[phase]
                require(set(s) == {"status", "correct_emit", "wrong_emit", "correct_action"}, "GROUP_SCORE_SCHEMA")
                require(s["status"] in ("emit", "abstain", "invalid"), "GROUP_STATUS")
                require(all(type(s[k]) is bool for k in ("correct_emit", "wrong_emit", "correct_action")), "GROUP_SCORE_TYPE")
                require(not (s["correct_emit"] and s["wrong_emit"]), "GROUP_SCORE_CONFLICT")
                require(s["correct_action"] == (s["correct_emit"] or (s["status"] == "abstain" and row["gold_is_abstain"])), "GROUP_ACTION_REPLAY")
            transition = row["answerable_transition"]
            if not row["gold_is_abstain"]:
                require(transition in ("00", "01", "10", "11"), "TRANSITION")
                require(transition == str(int(row["original"]["correct_emit"])) + str(int(row["revised"]["correct_emit"])), "TRANSITION_REPLAY")
                transitions[transition] += 1
                if row["original"]["correct_emit"] and row["revised"]["wrong_emit"]:
                    correct_to_wrong_emit += 1
                if row["original"]["correct_emit"] and row["revised"]["status"] == "abstain":
                    correct_to_abstain += 1
                if row["original"]["correct_emit"] and row["revised"]["status"] == "invalid":
                    correct_to_invalid += 1
            else:
                require(transition is None, "UNANSWERABLE_TRANSITION")
            flat.append({"condition": condition, "gold_is_abstain": row["gold_is_abstain"],
                         "original": row["original"], "revised": row["revised"]})
    require(len(flat) == 256, "GROUP_STATS_CASE_COUNT")
    result = {
        phase: {condition: summarize(flat, condition) for condition in ("all", *CONDITIONS)}
        for phase in ("original", "revised")
    }
    answerable_n = sum(not r["gold_is_abstain"] for r in flat)
    initially_wrong = transitions["00"] + transitions["01"]
    initially_correct = transitions["10"] + transitions["11"]
    transition_metrics = {
        "answerable_n": answerable_n,
        "counts": {k: transitions[k] for k in ("00", "01", "10", "11")},
        "repair_rate_among_initially_wrong": transitions["01"] / initially_wrong if initially_wrong else None,
        "harm_rate_among_initially_correct": transitions["10"] / initially_correct if initially_correct else None,
        "preservation_rate_among_initially_correct": transitions["11"] / initially_correct if initially_correct else None,
        "correct_to_wrong_emission": correct_to_wrong_emit,
        "correct_to_abstain": correct_to_abstain,
        "correct_to_invalid": correct_to_invalid,
    }
    return result, transition_metrics

def offline_guard(event, args):
    if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.gethostbyname",
                 "socket.sendto", "subprocess.Popen", "os.system"}:
        raise RuntimeError("R60_OFFLINE_INFERENCE_GUARD")

def run():
    started = time.monotonic()
    def budget():
        require(time.monotonic() - started < SOFT_CAP_SECONDS, "R60_SOFT_RUNTIME_CAP")
    print("R60_STAGE=INPUT_INTEGRITY", flush=True)
    contexts, gold, input_hashes = load_inputs()
    budget()
    print("R60_STAGE=MODEL_METADATA", flush=True)
    manifest = get_manifest()
    require(set(manifest) == set(FILES), "MODEL_MANIFEST_FILES")
    temp = tempfile.TemporaryDirectory(prefix="r60-qwen-", dir="/tmp")
    model_dir = Path(temp.name)
    nonweights = [n for n in FILES if n not in SHARDS]
    print("R60_STAGE=TOKENIZER_ASSET_ACQUISITION", flush=True)
    download_selected(model_dir, manifest, nonweights)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch, transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    require(bool(getattr(tok, "chat_template", None)), "CHAT_TEMPLATE_MISSING")
    original_lengths = []
    for cid, case in contexts.items():
        ids = token_ids(tok, messages(case))
        original_lengths.append(len(ids))
    max_original = max(original_lengths)
    print("R60_STAGE=TOKENIZER_PREFLIGHT_PASS", flush=True)
    budget()
    print("R60_STAGE=CUDA_PREFLIGHT", flush=True)
    require(torch.cuda.is_available(), "CUDA_UNAVAILABLE")
    gpu_count = int(torch.cuda.device_count())
    require(1 <= gpu_count <= 2, "GPU_COUNT")
    gpu_name = str(torch.cuda.get_device_name(0))
    require("T4" in gpu_name.upper(), "GPU_TYPE")
    props = torch.cuda.get_device_properties(0)
    require(int(props.total_memory) >= 14 * 1024**3, "GPU_MEMORY")
    print("R60_STAGE=WEIGHT_ACQUISITION", flush=True)
    download_selected(model_dir, manifest, list(SHARDS))
    config = json.loads((model_dir / "config.json").read_text())
    require(config.get("model_type") == "qwen3" and config.get("architectures") == ["Qwen3ForCausalLM"]
            and not config.get("auto_map"), "MODEL_ARCH")
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    require(set(index["weight_map"].values()) == set(SHARDS), "MODEL_WEIGHT_INDEX")
    budget()
    print("R60_STAGE=MODEL_LOAD", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.float16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
    ).eval()
    require(all(p.device.type == "cuda" and p.device.index == 0 and p.dtype == torch.float16
                for p in model.parameters()), "MODEL_DEVICE_DTYPE")
    params = sum(int(p.numel()) for p in model.parameters())
    require(3_500_000_000 <= params <= 4_500_000_000, "MODEL_PARAMETER_COUNT")
    torch.cuda.synchronize(0)
    peak_after_load = int(torch.cuda.max_memory_reserved(0))
    require(peak_after_load < int(0.94 * props.total_memory), "MODEL_MEMORY_HEADROOM")
    sys.addaudithook(offline_guard)
    print("R60_STAGE=GENERATION", flush=True)
    outputs, output_fingerprints = {}, []
    max_revision = 0
    max_output = 0
    for index_case, (cid, case) in enumerate(contexts.items(), start=1):
        budget()
        raw_original, n_original, out_original = generate_one(model, tok, torch, messages(case))
        raw_revised, n_revision, out_revision = generate_one(model, tok, torch, revision_messages(case, raw_original))
        outputs[cid] = {"original": raw_original, "revised": raw_revised}
        max_revision = max(max_revision, n_revision)
        max_output = max(max_output, out_original, out_revision)
        output_fingerprints.append([cid, sha(raw_original.encode("utf-8")), sha(raw_revised.encode("utf-8"))])
        if index_case % 32 == 0:
            print("R60_GENERATION_PROGRESS", flush=True)
    require(len(outputs) == 256 and len(output_fingerprints) == 256, "GENERATION_CASE_COUNT")
    group_stats = build_group_stats(contexts, gold, outputs)
    metrics, transitions = metrics_from_group_stats(group_stats)
    require(metrics["original"]["all"]["n"] == 256 and metrics["revised"]["all"]["n"] == 256, "METRIC_N")
    require(transitions["answerable_n"] == 128, "ANSWERABLE_N")
    require(metrics["original"]["all"]["unanswerable_n"] == 128, "UNANSWERABLE_N")
    require(max(original_lengths) <= MAX_INPUT_TOKENS and max_revision <= MAX_INPUT_TOKENS, "TOKEN_BUDGET")
    require(max_output <= MAX_NEW_TOKENS, "OUTPUT_BUDGET")
    group_path = Path("/kaggle/working/R60_PILOT_GROUP_STATS.json")
    receipt_path = Path("/kaggle/working/R60_PILOT_RECEIPT.json")
    group_path.write_bytes(canonical(group_stats))
    receipt = {
        "status": "R60_PILOT_LLM_COMPLETE",
        "source_commit": SOURCE_COMMIT,
        "kernel": KERNEL,
        "dataset": DATASET,
        "model": REPO,
        "model_revision": REV,
        "model_manifest": manifest,
        "model_weights_verified": True,
        "tokenizer_preflight": True,
        "tokenizer_chat_template_sha256": sha(str(tok.chat_template).encode("utf-8")),
        "input_hashes": input_hashes,
        "pilot_group_sha256": PILOT_GROUP_SHA,
        "groups": 64,
        "cases": 256,
        "generation_calls": 512,
        "max_input_tokens": max(max(original_lengths), max_revision),
        "max_original_input_tokens": max(original_lengths),
        "max_revision_input_tokens": max_revision,
        "max_new_tokens": max_output,
        "generation": {"do_sample": False, "num_beams": 1, "dtype": "float16", "attention": "sdpa"},
        "gpu_count": gpu_count,
        "gpu_name": gpu_name,
        "gpu_memory_bytes": int(props.total_memory),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "peak_after_model_load_bytes": peak_after_load,
        "parameter_count": params,
        "runtime_versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
        "runtime_seconds": round(time.monotonic() - started, 3),
        "wall_cap_seconds": WALL_CAP_SECONDS,
        "group_stats_sha256": sha(group_path.read_bytes()),
        "output_fingerprint_sha256": sha(canonical(sorted(output_fingerprints))),
        "raw_model_outputs_saved": False,
        "protected_split_read": False,
        "clinical_validation": False,
        "clinical_correctness_claim": False,
        "public_export_approved": False,
        "metrics": metrics,
        "answerable_transitions": transitions,
    }
    receipt_path.write_bytes(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
    print("R60_STAGE=AGGREGATE_RECEIPT_WRITTEN", flush=True)
    print("R60_PILOT_LLM_COMPLETE", flush=True)
    temp.cleanup()
    return receipt

if __name__ == "__main__":
    try:
        run()
    except Exception:
        print("R60_PILOT_BLOCKED_NO_RETRY", flush=True)
        raise SystemExit("R60_PILOT_BLOCKED_NO_RETRY") from None
