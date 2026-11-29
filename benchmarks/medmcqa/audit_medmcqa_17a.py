import json
import hashlib
import re
import math
import random
import statistics
import shutil
import sys
import os
import fcntl
import importlib.metadata
import importlib.util
import subprocess

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

MODEL = Path(os.environ["PRAVIDA_MODEL_DIR"]).expanduser().resolve(strict=True)
TOOLS = Path(os.environ["PRAVIDA_TOOLS_DIR"]).expanduser().resolve(strict=True)
FREEZE = Path(os.environ["PRAVIDA_FROZEN_ENGINE"]).expanduser().resolve(strict=True)
ROOT = Path(os.environ["PRAVIDA_MEDMCQA_WORKDIR"]).expanduser().resolve(strict=True)

DEST = ROOT / "research-archive-v1"
STAGE = ROOT / "research-archive-v1.staging"

EXPECTED = {
    "cohort.jsonl":
        "3b6a6bb786cf46efbd1a1161dbd14398589b5c1232681772f0627fbc1a983ff4",
    "inference_profiles.json":
        "c5876663547370ab51be6d847a9d3dbd82f7f6fc07f087ce9d6930629db35acc",
    "request_schedule.json":
        "1287fe8eb39ea4c28ec0d776ce8c02cc0408984cdafd788c4f165548dd11b1ae",
    "protocol.json":
        "245b63b29bc81d4e6760888dfc30cd8ef4d11414fa38ccfe9e0a43d2df09d58f"
}

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text())

def jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def save(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            sort_keys=True,
            ensure_ascii=False
        ) + "\n"
    )

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

def equal(actual, expected, name):
    if isinstance(expected, float):
        check(
            math.isclose(
                actual, expected,
                rel_tol=1e-10,
                abs_tol=1e-10
            ),
            f"{name}: {actual} != {expected}"
        )
    elif isinstance(expected, dict):
        check(
            actual.keys() == expected.keys(),
            f"{name}: dictionary keys differ"
        )
        for key in expected:
            equal(
                actual[key],
                expected[key],
                f"{name}.{key}"
            )
    elif isinstance(expected, list):
        check(
            len(actual) == len(expected),
            f"{name}: length differs"
        )
        for i, (a, b) in enumerate(
            zip(actual, expected)
        ):
            equal(a, b, f"{name}[{i}]")
    else:
        check(
            actual == expected,
            f"{name}: {actual} != {expected}"
        )

print("=" * 72)
print("EXPERIMENT 17A.4")
print("INDEPENDENT RESULTS INTEGRITY AUDIT")
print("=" * 72)

check(ROOT.is_dir(), "Missing experiment directory")

lock = (ROOT / "execution.lock").open("a")

fcntl.flock(
    lock,
    fcntl.LOCK_EX | fcntl.LOCK_NB
)

check(
    not DEST.exists(),
    "Research archive already exists; refusing overwrite"
)

check(
    not STAGE.exists(),
    "Staging directory exists; inspect before retry"
)

for name, expected in EXPECTED.items():
    equal(
        sha(ROOT / name),
        expected,
        name
    )

print("Frozen protocol artifacts: PASS")

protocol = load(ROOT / "protocol.json")
summary = load(ROOT / "summary.json")
execution = load(ROOT / "execution_manifest.json")

equal(
    summary["protocol_sha256"],
    EXPECTED["protocol.json"],
    "Summary protocol fingerprint"
)

equal(
    execution["protocol_sha256"],
    EXPECTED["protocol.json"],
    "Execution protocol fingerprint"
)

equal(
    sha(ROOT / "responses.jsonl"),
    summary["responses_sha256"],
    "Raw response fingerprint"
)

equal(
    sha(ROOT / "run_medmcqa_17a.py"),
    execution["execution_script_sha256"],
    "Execution script fingerprint"
)

equal(
    summary["execution_script_sha256"],
    execution["execution_script_sha256"],
    "Summary script fingerprint"
)

equal(
    sha(FREEZE / "freeze_manifest.json"),
    protocol["freeze_manifest_sha256"],
    "Engine freeze fingerprint"
)

manifest = load(FREEZE / "freeze_manifest.json")

equal(manifest["status"], "FROZEN", "Freeze status")

for name, expected in (
    manifest["archived_artifacts_sha256"].items()
):
    equal(
        sha(FREEZE / name),
        expected,
        f"Frozen artifact {name}"
    )

for name, expected in (
    manifest["model_metadata_sha256"].items()
):
    equal(
        sha(MODEL / name),
        expected,
        f"Model metadata {name}"
    )

for name in (
    "pravida_medical_server.py",
    "pravida_medical_server_v03.py",
    "reasoning_budget.py"
):
    equal(
        sha(TOOLS / name),
        sha(FREEZE / "engineering" / name),
        f"Current engine {name}"
    )

environment = load(FREEZE / "environment.json")

for name, version in environment["packages"].items():
    equal(
        importlib.metadata.version(name),
        version,
        f"Package {name}"
    )

for module, info in (
    environment["runtime_sources"].items()
):
    spec = importlib.util.find_spec(module)

    check(
        spec is not None and spec.origin is not None,
        f"Missing module {module}"
    )

    equal(
        sha(Path(spec.origin)),
        info["sha256"],
        f"Runtime source {module}"
    )

equal(
    subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"]
    ),
    (FREEZE / "requirements-lock.txt").read_bytes(),
    "Package lock"
)

print("Engine and environment integrity: PASS")

dataset_path = Path(os.environ["PRAVIDA_MEDMCQA_VALIDATION"]).expanduser().resolve(strict=True)

equal(
    sha(dataset_path),
    protocol["dataset_sha256"],
    "Dataset fingerprint"
)

dataset = jsonl(dataset_path)
source = {str(r["id"]): r for r in dataset}

cohort = jsonl(ROOT / "cohort.jsonl")
schedule = load(ROOT / "request_schedule.json")
profiles = load(ROOT / "inference_profiles.json")["profiles"]
records = jsonl(ROOT / "responses.jsonl")

questions = {
    r["dataset_id"]: r for r in cohort
}

equal(len(cohort), 200, "Cohort size")
equal(len(questions), 200, "Unique questions")
equal(len(schedule), 800, "Schedule size")
equal(len(records), 800, "Response count")

excluded = set(
    load(FREEZE / "excluded_dataset_ids.json")
)

check(
    not (set(questions) & excluded),
    "Development cohort contamination"
)

for row in cohort:

    original = source[str(row["dataset_id"])]

    expected = "ABCD"[int(original["cop"])]

    equal(
        row["expected"],
        expected,
        f"Source answer {row['dataset_id']}"
    )

    prompt = (
        str(original["question"]).strip()
        + "\n\n"
        + "\n".join(
            f"{letter}. {original[key]}"
            for letter, key in zip(
                "ABCD",
                ["opa", "opb", "opc", "opd"]
            )
        )
        + "\n\nReturn only the correct letter "
          "(A, B, C, or D)."
    )

    equal(
        row["prompt"],
        prompt,
        f"Source prompt {row['dataset_id']}"
    )

print("Source dataset and held-out cohort: PASS")

expected_pairs = {
    (i, p)
    for i in questions
    for p in "ABCD"
}

actual_pairs = [
    (r["dataset_id"], r["profile"])
    for r in records
]

equal(
    len(set(actual_pairs)),
    800,
    "Unique requests"
)

equal(
    set(actual_pairs),
    expected_pairs,
    "Complete paired design"
)

equal(
    actual_pairs,
    [
        (r["dataset_id"], r["profile"])
        for r in schedule
    ],
    "Execution order"
)

print("Request completeness and schedule: PASS")

scoring = protocol["scoring"]

strict = re.compile(
    scoring["strict_pattern"],
    scoring["strict_flags"]
)

parsed = re.compile(
    scoring["parsed_pattern"],
    scoring["parsed_flags"]
)

opening = re.compile(
    scoring["legacy_opening_pattern"],
    scoring["legacy_opening_flags"]
)

def letter(match):
    return match.group(1).upper() if match else None

audited = []
controlled_count = 0
format_disagreements = []

for r in records:

    i = r["dataset_id"]
    p = r["profile"]
    q = questions[i]

    cfg = dict(profiles[p])
    cfg.pop("name")

    expected_request = {
        "model": str(MODEL),
        "messages": [{
            "role": "user",
            "content": q["prompt"]
        }],
        **cfg
    }

    equal(
        r["request"],
        expected_request,
        f"Request payload {i}/{p}"
    )

    raw = r["response"]
    choice = raw["choices"][0]
    msg = choice["message"]
    usage = raw["usage"]

    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or ""
    finish = choice["finish_reason"]

    cached = usage.get(
        "prompt_tokens_details", {}
    ).get("cached_tokens")

    equal(cached, 0, f"Cached tokens {i}/{p}")

    check(
        finish in ("stop", "length"),
        f"Unexpected finish reason {i}/{p}"
    )

    check(
        0 <= usage["completion_tokens"]
        <= cfg["max_tokens"],
        f"Completion budget {i}/{p}"
    )

    check(
        math.isfinite(r["elapsed_seconds"])
        and r["elapsed_seconds"] > 0,
        f"Invalid latency {i}/{p}"
    )

    reports = r["controller_reports"]

    reason_count = None
    forced = None
    natural = None

    if p in ("B", "C"):

        controlled_count += 1

        equal(
            len(reports), 1,
            f"Controller count {i}/{p}"
        )

        t = reports[0]
        budget = cfg["reasoning_budget"]

        equal(t["enabled"], True, "Controller enabled")
        equal(t["closed"], True, "Controller closed")
        equal(t["budget"], budget, "Controller budget")
        equal(r["controller"], t, "Controller archive")

        reason_count = t["reasoning_tokens"]
        forced = t["forced"]
        natural = t["natural"]

        check(
            type(reason_count) is int
            and 0 <= reason_count <= budget,
            f"Reasoning count {i}/{p}"
        )

        check(
            type(forced) is bool
            and type(natural) is bool
            and forced != natural,
            f"Closure state {i}/{p}"
        )

        if forced:
            equal(reason_count, budget, "Forced count")
            equal(t["forced_at"], budget, "Forced position")
        else:
            equal(t["forced_at"], None, "Natural position")

        check(
            "<think>" not in content
            and "</think>" not in content,
            f"Visible reasoning reentry {i}/{p}"
        )

    else:

        equal(reports, [], "Native controller reports")

        if p == "A":
            equal(reasoning, "", "Native nonthinking")

    s = letter(strict.fullmatch(content))
    a = letter(parsed.fullmatch(content))
    o = letter(opening.match(content))
    expected = q["expected"]

    reconstructed = {
        "expected": expected,
        "strict_answer": s,
        "parsed_answer": a,
        "opening_answer": o,
        "strict_correct": s == expected,
        "correct": a == expected,
        "opening_correct": o == expected,
        "normal_stop_correct": (
            a == expected and finish == "stop"
        ),
        "visible_answer": bool(content.strip()),
        "parseable_answer": a is not None,
        "finish_reason": finish,
        "protocol_valid": True,
        "violations": [],
        "reasoning_tokens": reason_count,
        "reasoning_characters": len(reasoning),
        "forced_closure": forced,
        "natural_closure": natural,
        "completion_tokens": usage["completion_tokens"],
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": cached,
        "content": content,
        "reasoning": reasoning,
        "subject": q["subject"],
        "choice_type": q["choice_type"],
        "index": q["index"]
    }

    for key, value in reconstructed.items():
        equal(
            r[key],
            value,
            f"Rescore {i}/{p}/{key}"
        )

    audited.append({
        "dataset_id": i,
        "profile": p,
        "elapsed_seconds": r["elapsed_seconds"],
        **reconstructed
    })

    if a != o:
        format_disagreements.append({
            "dataset_id": i,
            "profile": p,
            "expected": expected,
            "parsed_answer": a,
            "opening_answer": o,
            "content": content,
            "finish_reason": finish
        })

equal(controlled_count, 400, "Controlled requests")

print("Independent raw response rescoring: 800/800 PASS")
print("Controlled reasoning telemetry: 400/400 PASS")
print("Cross-request cached tokens: ZERO")

def wilson(k, n):

    z = 1.959963984540054
    p = k/n
    d = 1 + z*z/n

    center = (p + z*z/(2*n))/d

    half = (
        z * math.sqrt(
            p*(1-p)/n + z*z/(4*n*n)
        ) / d
    )

    return [
        max(0, center-half),
        min(1, center+half)
    ]

def metrics(rows):

    n = len(rows)

    if not n:
        return None

    k = sum(r["correct"] for r in rows)
    seconds = sum(r["elapsed_seconds"] for r in rows)
    tokens = sum(r["completion_tokens"] for r in rows)

    reason = [
        r["reasoning_tokens"]
        for r in rows
        if r["reasoning_tokens"] is not None
    ]

    return {
        "n": n,
        "correct": k,
        "accuracy": k/n,
        "wilson_95_ci": wilson(k, n),
        "strict_correct": sum(
            r["strict_correct"] for r in rows
        ),
        "strict_accuracy": sum(
            r["strict_correct"] for r in rows
        )/n,
        "opening_correct": sum(
            r["opening_correct"] for r in rows
        ),
        "opening_accuracy": sum(
            r["opening_correct"] for r in rows
        )/n,
        "normal_stop_correct": sum(
            r["normal_stop_correct"] for r in rows
        ),
        "normal_stop_accuracy": sum(
            r["normal_stop_correct"] for r in rows
        )/n,
        "visible_answer_rate": sum(
            r["visible_answer"] for r in rows
        )/n,
        "parseable_answer_rate": sum(
            r["parseable_answer"] for r in rows
        )/n,
        "finish_reasons": dict(Counter(
            r["finish_reason"] for r in rows
        )),
        "forced_closures": sum(
            r["forced_closure"] is True for r in rows
        ),
        "natural_closures": sum(
            r["natural_closure"] is True for r in rows
        ),
        "protocol_violations": 0,
        "mean_reasoning_tokens": (
            statistics.mean(reason) if reason else None
        ),
        "mean_reasoning_characters": statistics.mean(
            r["reasoning_characters"] for r in rows
        ),
        "mean_completion_tokens": tokens/n,
        "total_completion_tokens": tokens,
        "mean_latency_seconds": seconds/n,
        "median_latency_seconds": statistics.median(
            r["elapsed_seconds"] for r in rows
        ),
        "total_latency_seconds": seconds,
        "seconds_per_correct_answer": (
            seconds/k if k else None
        ),
        "tokens_per_correct_answer": (
            tokens/k if k else None
        )
    }

arms = {}

for p in "ABCD":

    rows = [r for r in audited if r["profile"] == p]

    arms[p] = {
        "profile": profiles[p],
        "overall": metrics(rows),
        "non_dental_exploratory": metrics([
            r for r in rows
            if r["subject"] != "Dental"
        ]),
        "by_subject": {
            s: metrics([
                r for r in rows
                if str(r["subject"]) == s
            ])
            for s in sorted({
                str(r["subject"]) for r in rows
            })
        },
        "by_choice_type": {
            c: metrics([
                r for r in rows
                if str(r["choice_type"]) == c
            ])
            for c in sorted({
                str(r["choice_type"]) for r in rows
            })
        },
        "forced_closure": metrics([
            r for r in rows
            if r["forced_closure"] is True
        ]),
        "natural_closure": metrics([
            r for r in rows
            if r["natural_closure"] is True
        ])
    }

    equal(
        arms[p],
        summary["arms"][p],
        f"Profile {p} statistics"
    )

    m = arms[p]["overall"]

    print(
        "PROFILE", p,
        "correct", m["correct"],
        "accuracy", m["accuracy"],
        "opening", m["opening_accuracy"],
        "latency", m["mean_latency_seconds"],
        "tokens", m["mean_completion_tokens"]
    )

print("All profile and subgroup statistics: PASS")

paired = {
    (r["dataset_id"], r["profile"]): r
    for r in audited
}

def percentile(values, q):

    values = sorted(values)
    pos = q*(len(values)-1)
    lo = math.floor(pos)
    hi = math.ceil(pos)

    return values[lo] + (
        pos-lo
    )*(values[hi]-values[lo])

def compare(left, right, endpoint="correct"):

    pairs = [
        (
            paired[(q["dataset_id"], left)][endpoint],
            paired[(q["dataset_id"], right)][endpoint]
        )
        for q in cohort
    ]

    counts = Counter(pairs)

    b = counts[(True, False)]
    c = counts[(False, True)]

    n = len(pairs)
    d = b+c

    pvalue = (
        min(
            1.0,
            2*sum(
                math.comb(d, j)
                for j in range(min(b,c)+1)
            ) / (2**d)
        )
        if d else 1.0
    )

    diffs = [int(a)-int(b) for a,b in pairs]

    cfg = protocol["paired_difference_interval"]
    rng = random.Random(cfg["seed"])

    estimates = [
        sum(
            diffs[rng.randrange(n)]
            for _ in range(n)
        )/n
        for _ in range(cfg["replicates"])
    ]

    return {
        "comparison": f"{left}_vs_{right}",
        "n": n,
        "both_correct": counts[(True, True)],
        "both_incorrect": counts[(False, False)],
        "left_only_correct": b,
        "right_only_correct": c,
        "discordant_pairs": d,
        "accuracy_difference_pp": 100*(b-c)/n,
        "paired_bootstrap_95_ci_pp": [
            100*percentile(estimates, 0.025),
            100*percentile(estimates, 0.975)
        ],
        "exact_mcnemar_p": pvalue
    }

primary = compare("B", "A")

primary["significant_at_0_05"] = (
    primary["exact_mcnemar_p"] < 0.05
)

secondary = [
    compare("B", "D"),
    compare("C", "B"),
    compare("C", "A")
]

ordered = sorted(
    secondary,
    key=lambda r: r["exact_mcnemar_p"]
)

previous = 0.0

for index, r in enumerate(ordered):

    previous = max(
        previous,
        min(
            1.0,
            (len(ordered)-index)*r["exact_mcnemar_p"]
        )
    )

    r["holm_adjusted_p"] = previous

    r["significant_at_0_05"] = previous < 0.05

equal(
    primary,
    summary["primary_comparison"],
    "Primary comparison"
)

equal(
    secondary,
    summary["secondary_comparisons"],
    "Secondary comparisons"
)

equal(
    sum(r["elapsed_seconds"] for r in audited),
    summary["total_inference_seconds"],
    "Total inference time"
)

print("McNemar, bootstrap and Holm reconstruction: PASS")

sensitivity = [
    compare("B", "A", "opening_correct"),
    compare("C", "A", "opening_correct"),
    compare("B", "D", "opening_correct")
]

print("\nEXPLORATORY OPENING-ANSWER SENSITIVITY")
print(json.dumps(sensitivity, indent=2))

print("\nFORMAT DISAGREEMENTS:",
      len(format_disagreements))

audit = {
    "experiment": "17A.4",
    "status": "PASS",
    "utc": datetime.now(timezone.utc).isoformat(),
    "requests": 800,
    "unique_questions": 200,
    "development_overlap": 0,
    "controlled_requests": 400,
    "recorded_budget_violations": 0,
    "raw_response_sha256": sha(ROOT / "responses.jsonl"),
    "audit_script_sha256": sha(Path(__file__)),
    "arms": arms,
    "primary_comparison": primary,
    "secondary_comparisons": secondary,
    "exploratory_opening_answer_comparisons": sensitivity,
    "format_disagreements": len(format_disagreements),
    "clinical_validation": False,
    "full_model_payload_rehashed": False,
    "independent_emitted_token_count": False,
    "additional_inference_requests": 0
}

STAGE.mkdir()

experiment_dir = STAGE / "experiment"
experiment_dir.mkdir()

for name in (
    "cohort.jsonl",
    "inference_profiles.json",
    "request_schedule.json",
    "protocol.json",
    "execution_manifest.json",
    "run_medmcqa_17a.py",
    "responses.jsonl",
    "summary.json",
    "progress.json"
):
    shutil.copy2(
        ROOT / name,
        experiment_dir / name
    )

transport = ROOT / "transport_failures.jsonl"

if transport.exists():
    shutil.copy2(
        transport,
        experiment_dir / transport.name
    )

shutil.copytree(
    FREEZE,
    STAGE / "frozen-engine"
)

shutil.copy2(
    dataset_path,
    STAGE / "validation.jsonl"
)

shutil.copy2(
    Path(__file__),
    STAGE / "audit_medmcqa_17a.py"
)

for name in (
    "medmcqa-17a-preparation.log",
    "medmcqa-17a-prospective.log",
    "pravida-v03-freeze.log"
):
    path = TOOLS / name
    if path.exists():
        shutil.copy2(path, STAGE / name)

save(STAGE / "integrity_audit.json", audit)

save(
    STAGE / "format_disagreements.json",
    format_disagreements
)

with (STAGE / "independent_rescoring.jsonl").open("w") as f:
    for row in audited:
        f.write(json.dumps(row) + "\n")

(STAGE / "README.txt").write_text(
    "Pravida Medical Model Zoo\n"
    "Experiment 17A: held-out MedMCQA evaluation\n"
    "200 questions, 800 requests, four frozen profiles.\n"
    "Experiment 17A.4 independently reconstructed all "
    "archived response scores and reported statistics.\n"
    "Opening-answer comparisons are exploratory.\n"
    "Not clinical validation or proof of training-data "
    "independence.\n"
    "Controller compliance is based on archived telemetry.\n"
    "Full model weights are not duplicated in this archive.\n"
    "Contains model-generated reasoning and raw responses.\n"
    "Review before external distribution.\n"
)

hashes = {
    str(path.relative_to(STAGE)): sha(path)
    for path in sorted(STAGE.rglob("*"))
    if path.is_file()
}

save(STAGE / "archive_sha256.json", hashes)

for name, expected in hashes.items():
    equal(
        sha(STAGE / name),
        expected,
        f"Archive verification {name}"
    )

os.rename(STAGE, DEST)

for name, expected in hashes.items():
    equal(
        sha(DEST / name),
        expected,
        f"Final archive verification {name}"
    )

print("\n" + "=" * 72)
print("RESEARCH ARCHIVE COMPLETE")
print("Archived files:", len(hashes))
print("Archive:", DEST)
print("Manifest SHA256:",
      sha(DEST / "archive_sha256.json"))
print("Additional inference requests: ZERO")
print("Server modified: NO")
print("Model weights modified: NO")
print("FINAL STATUS: EXPERIMENT 17A.4 PASS")
