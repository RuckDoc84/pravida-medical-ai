import json
import hashlib
import time
import re
import math
import random
import statistics
import urllib.request
import importlib.metadata
import importlib.util
import subprocess
import sys
import os
import fcntl

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

MODEL = Path(os.environ["PRAVIDA_MODEL_DIR"]).expanduser().resolve(strict=True)
TOOLS = Path(os.environ["PRAVIDA_TOOLS_DIR"]).expanduser().resolve(strict=True)
FREEZE = Path(os.environ["PRAVIDA_FROZEN_ENGINE"]).expanduser().resolve(strict=True)
OUT = Path(os.environ["PRAVIDA_MEDMCQA_WORKDIR"]).expanduser().resolve(strict=True)
SERVER_LOG = Path(os.environ["PRAVIDA_SERVER_LOG"]).expanduser().resolve(strict=True)

URL = "http://127.0.0.1:8080"

PREFIX = "PRAVIDA_REASONING_CONTROLLER:"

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

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def read_jsonl(path):
    if not path.exists():
        return []

    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def write_once(path, obj):
    content = json.dumps(
        obj,
        indent=2,
        sort_keys=True,
        ensure_ascii=False
    ).encode()

    if path.exists():
        assert path.read_bytes() == content, (
            "Frozen execution artifact differs",
            str(path)
        )
    else:
        path.write_bytes(content)

def write_json(path, obj):
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False
        )
    )

    os.replace(temporary, path)

def append_jsonl(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())

def get(endpoint):
    with urllib.request.urlopen(
        URL + endpoint,
        timeout=15
    ) as response:
        assert response.status == 200
        return json.loads(response.read())

print("=" * 72)
print("EXPERIMENT 17A.2")
print("PROSPECTIVE MEDMCQA EVALUATION")
print("=" * 72)

assert OUT.is_dir()
assert SERVER_LOG.is_file()

lock = (OUT / "execution.lock").open("a")

fcntl.flock(
    lock,
    fcntl.LOCK_EX | fcntl.LOCK_NB
)

for name, expected in EXPECTED.items():

    actual = sha256(OUT / name)

    assert actual == expected, (
        "Frozen artifact mismatch",
        name, actual, expected
    )

    print("FROZEN ARTIFACT: PASS", name)

protocol = read_json(
    OUT / "protocol.json"
)

manifest_path = FREEZE / "freeze_manifest.json"

assert sha256(manifest_path) == (
    protocol["freeze_manifest_sha256"]
)

manifest = read_json(manifest_path)

assert manifest["status"] == "FROZEN"

for relative, expected in (
    manifest["archived_artifacts_sha256"].items()
):
    assert sha256(
        FREEZE / relative
    ) == expected, relative

for name, expected in (
    manifest["model_metadata_sha256"].items()
):
    assert sha256(
        MODEL / name
    ) == expected, name

for name in (
    "pravida_medical_server.py",
    "pravida_medical_server_v03.py",
    "reasoning_budget.py"
):
    assert sha256(
        TOOLS / name
    ) == sha256(
        FREEZE / "engineering" / name
    ), name

environment = read_json(
    FREEZE / "environment.json"
)

for name, version in (
    environment["packages"].items()
):
    assert (
        importlib.metadata.version(name)
        == version
    ), name

for module, info in (
    environment["runtime_sources"].items()
):
    spec = importlib.util.find_spec(module)

    assert spec is not None
    assert spec.origin is not None

    assert sha256(
        Path(spec.origin)
    ) == info["sha256"], module

assert subprocess.check_output(
    [sys.executable, "-m", "pip", "freeze"]
) == (
    FREEZE / "requirements-lock.txt"
).read_bytes()

assert sha256(
    Path(os.environ["PRAVIDA_MEDMCQA_VALIDATION"]).expanduser().resolve(strict=True)
) == protocol["dataset_sha256"]

print("Engine and environment integrity: PASS")

assert get("/health")["status"] == "ok"

assert str(MODEL) in {
    r["id"] for r in get("/v1/models")["data"]
}

ready = read_json(
    TOOLS / "pravida-server-ready.json"
)

assert ready["status"] == "model_loaded"
assert ready["model"] == str(MODEL)
assert ready["batching"] is False
assert ready["cross_request_cache"] is False

assert 300 < ready["resident_gib"] < 310

print("Production server readiness: PASS")

cohort = read_jsonl(
    OUT / "cohort.jsonl"
)

schedule = read_json(
    OUT / "request_schedule.json"
)

profiles = read_json(
    OUT / "inference_profiles.json"
)["profiles"]

assert len(cohort) == 200
assert len(schedule) == 800

questions = {
    r["dataset_id"]: r
    for r in cohort
}

assert len(questions) == 200

excluded = set(
    read_json(
        FREEZE / "excluded_dataset_ids.json"
    )
)

assert not (set(questions) & excluded)

planned = {
    (r["dataset_id"], r["profile"])
    for r in schedule
}

assert len(planned) == 800

assert planned == {
    (i, p)
    for i in questions
    for p in "ABCD"
}

scoring = protocol["scoring"]

STRICT = re.compile(
    scoring["strict_pattern"],
    scoring["strict_flags"]
)

PARSED = re.compile(
    scoring["parsed_pattern"],
    scoring["parsed_flags"]
)

OPENING = re.compile(
    scoring["legacy_opening_pattern"],
    scoring["legacy_opening_flags"]
)

def answer_from(match):
    return (
        match.group(1).upper()
        if match else None
    )

assert answer_from(
    PARSED.fullmatch("Answer: C")
) == "C"

assert PARSED.fullmatch(
    "A patient presents with fever."
) is None

assert PARSED.fullmatch("A or B") is None

print("Frozen scoring parser: PASS")

execution_manifest = {
    "experiment": "17A.2",
    "protocol_sha256": EXPECTED["protocol.json"],
    "execution_script_sha256": sha256(
        Path(__file__)
    ),
    "freeze_manifest_sha256":
        protocol["freeze_manifest_sha256"],
    "planned_requests": 800
}

write_once(
    OUT / "execution_manifest.json",
    execution_manifest
)

script_archive = OUT / "run_medmcqa_17a.py"

if script_archive.exists():
    assert sha256(script_archive) == sha256(
        Path(__file__)
    )
else:
    script_archive.write_bytes(
        Path(__file__).read_bytes()
    )

archive = OUT / "responses.jsonl"

failures = OUT / "transport_failures.jsonl"

results = read_jsonl(archive)

completed = {
    (r["dataset_id"], r["profile"])
    for r in results
}

assert len(completed) == len(results)
assert completed.issubset(planned)

assert all(
    r["protocol_valid"] for r in results
), "Previous protocol violation requires investigation"

assert completed == {
    (r["dataset_id"], r["profile"])
    for r in schedule[:len(results)]
}, "Archive is not a valid schedule prefix"

print("Previously completed:", len(results))
print("Remaining requests:", 800 - len(results))

def controller_reports(offset, inode, required):

    deadline = time.monotonic() + (
        20 if required else 0.5
    )

    while True:

        stat = SERVER_LOG.stat()

        assert stat.st_ino == inode
        assert stat.st_size >= offset

        with SERVER_LOG.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(
                errors="replace"
            )

        reports = []

        for line in text.splitlines():

            if PREFIX not in line:
                continue

            try:
                reports.append(
                    json.loads(
                        line.split(
                            PREFIX, 1
                        )[1].strip()
                    )
                )
            except json.JSONDecodeError:
                continue

        if reports or time.monotonic() >= deadline:
            return reports

        time.sleep(0.1)

def evaluate(item):

    dataset_id = item["dataset_id"]
    profile = item["profile"]

    row = questions[dataset_id]

    config = dict(profiles[profile])

    config.pop("name")

    request = {
        "model": str(MODEL),
        "messages": [{
            "role": "user",
            "content": row["prompt"]
        }],
        **config
    }

    controlled = profile in ("B", "C")

    stat = SERVER_LOG.stat()

    offset = stat.st_size
    inode = stat.st_ino

    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(request).encode(),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    started = time.perf_counter()
    started_utc = utc()

    try:

        with urllib.request.urlopen(
            req,
            timeout=300
        ) as response:

            status = response.status
            raw = json.loads(response.read())

        assert status == 200

    except Exception as exc:

        append_jsonl(failures, {
            "utc": utc(),
            "dataset_id": dataset_id,
            "profile": profile,
            "request": request,
            "error": repr(exc)
        })

        raise

    elapsed = time.perf_counter() - started

    reports = controller_reports(
        offset, inode, controlled
    )

    choice = raw["choices"][0]
    message = choice["message"]
    usage = raw["usage"]

    content = message.get("content") or ""
    reasoning = message.get("reasoning") or ""

    finish = choice["finish_reason"]

    cached = usage.get(
        "prompt_tokens_details", {}
    ).get("cached_tokens")

    strict_answer = answer_from(
        STRICT.fullmatch(content)
    )

    parsed_answer = answer_from(
        PARSED.fullmatch(content)
    )

    opening_answer = answer_from(
        OPENING.match(content)
    )

    violations = []

    if cached != 0:
        violations.append("unexpected_cache")

    if usage["completion_tokens"] > request["max_tokens"]:
        violations.append("completion_limit")

    if profile == "A" and reasoning:
        violations.append("unexpected_reasoning")

    if finish not in ("stop", "length"):
        violations.append("unexpected_finish_reason")

    telemetry = None
    reasoning_tokens = None
    forced = None
    natural = None

    if controlled:

        if len(reports) != 1:

            violations.append(
                "missing_or_ambiguous_controller"
            )

        else:

            telemetry = reports[0]

            budget = request["reasoning_budget"]

            reasoning_tokens = telemetry.get(
                "reasoning_tokens"
            )

            forced = telemetry.get("forced")
            natural = telemetry.get("natural")

            valid = (
                telemetry.get("enabled") is True
                and telemetry.get("closed") is True
                and telemetry.get("budget") == budget
                and type(reasoning_tokens) is int
                and 0 <= reasoning_tokens <= budget
                and type(forced) is bool
                and type(natural) is bool
                and forced != natural
                and (
                    (
                        forced
                        and telemetry.get(
                            "forced_at"
                        ) == budget
                        and reasoning_tokens == budget
                    )
                    or (
                        natural
                        and telemetry.get(
                            "forced_at"
                        ) is None
                    )
                )
            )

            if not valid:
                violations.append(
                    "controller_budget_violation"
                )

        if (
            "<think>" in content
            or "</think>" in content
        ):
            violations.append(
                "visible_reasoning_reentry"
            )

    elif reports:

        violations.append(
            "controller_active_in_native_mode"
        )

    protocol_valid = not violations

    expected = row["expected"]

    correct = (
        protocol_valid
        and parsed_answer == expected
    )

    return {
        "index": row["index"],
        "dataset_id": dataset_id,
        "profile": profile,
        "subject": row["subject"],
        "choice_type": row["choice_type"],
        "expected": expected,
        "strict_answer": strict_answer,
        "parsed_answer": parsed_answer,
        "opening_answer": opening_answer,
        "strict_correct": (
            protocol_valid
            and strict_answer == expected
        ),
        "correct": correct,
        "opening_correct": (
            protocol_valid
            and opening_answer == expected
        ),
        "normal_stop_correct": (
            correct and finish == "stop"
        ),
        "visible_answer": bool(content.strip()),
        "parseable_answer": parsed_answer is not None,
        "finish_reason": finish,
        "protocol_valid": protocol_valid,
        "violations": violations,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_characters": len(reasoning),
        "forced_closure": forced,
        "natural_closure": natural,
        "completion_tokens": usage[
            "completion_tokens"
        ],
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": cached,
        "elapsed_seconds": elapsed,
        "started_utc": started_utc,
        "completed_utc": utc(),
        "controller": telemetry,
        "controller_reports": reports,
        "content": content,
        "reasoning": reasoning,
        "request": request,
        "response": raw
    }

session_started = time.perf_counter()

for item in schedule:

    key = (
        item["dataset_id"],
        item["profile"]
    )

    if key in completed:
        continue

    result = evaluate(item)

    append_jsonl(archive, result)

    results.append(result)
    completed.add(key)

    print(
        f"[{len(results):03d}/800]",
        f"Q{result['index']:03d}",
        f"profile={result['profile']}",
        f"answer={result['parsed_answer']}",
        f"expected={result['expected']}",
        f"correct={result['correct']}",
        f"reason={result['reasoning_tokens']}",
        f"finish={result['finish_reason']}",
        f"seconds={result['elapsed_seconds']:.3f}",
        flush=True
    )

    assert result["protocol_valid"], (
        "Protocol violation: evaluation halted",
        result["violations"]
    )

    if len(results) % 20 == 0:

        write_json(
            OUT / "progress.json",
            {
                "completed_requests": len(results),
                "remaining_requests": 800 - len(results),
                "utc": utc(),
                "health": get("/health")
            }
        )

        print(
            "CHECKPOINT:",
            len(results),
            "/ 800 requests archived",
            flush=True
        )

assert len(results) == 800
assert completed == planned

print("\nALL 800 INFERENCE REQUESTS COMPLETE")

def wilson(k, n):

    if not n:
        return None

    z = 1.959963984540054

    p = k / n

    denominator = 1 + z*z/n

    center = (
        p + z*z/(2*n)
    ) / denominator

    half = (
        z * math.sqrt(
            p*(1-p)/n + z*z/(4*n*n)
        ) / denominator
    )

    return [
        max(0.0, center-half),
        min(1.0, center+half)
    ]

def summarize(rows):

    n = len(rows)

    if not n:
        return None

    k = sum(r["correct"] for r in rows)

    seconds = sum(
        r["elapsed_seconds"] for r in rows
    )

    tokens = sum(
        r["completion_tokens"] for r in rows
    )

    reason_counts = [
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
        ) / n,
        "opening_correct": sum(
            r["opening_correct"] for r in rows
        ),
        "opening_accuracy": sum(
            r["opening_correct"] for r in rows
        ) / n,
        "normal_stop_correct": sum(
            r["normal_stop_correct"] for r in rows
        ),
        "normal_stop_accuracy": sum(
            r["normal_stop_correct"] for r in rows
        ) / n,
        "visible_answer_rate": sum(
            r["visible_answer"] for r in rows
        ) / n,
        "parseable_answer_rate": sum(
            r["parseable_answer"] for r in rows
        ) / n,
        "finish_reasons": dict(Counter(
            r["finish_reason"] for r in rows
        )),
        "forced_closures": sum(
            r["forced_closure"] is True
            for r in rows
        ),
        "natural_closures": sum(
            r["natural_closure"] is True
            for r in rows
        ),
        "protocol_violations": sum(
            not r["protocol_valid"] for r in rows
        ),
        "mean_reasoning_tokens": (
            statistics.mean(reason_counts)
            if reason_counts else None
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

by_profile = {
    p: [
        r for r in results
        if r["profile"] == p
    ]
    for p in "ABCD"
}

arms = {}

for p, rows in by_profile.items():

    assert len(rows) == 200

    arms[p] = {
        "profile": profiles[p],
        "overall": summarize(rows),
        "non_dental_exploratory": summarize([
            r for r in rows
            if r["subject"] != "Dental"
        ]),
        "by_subject": {
            subject: summarize([
                r for r in rows
                if str(r["subject"]) == subject
            ])
            for subject in sorted({
                str(r["subject"]) for r in rows
            })
        },
        "by_choice_type": {
            kind: summarize([
                r for r in rows
                if str(r["choice_type"]) == kind
            ])
            for kind in sorted({
                str(r["choice_type"]) for r in rows
            })
        },
        "forced_closure": summarize([
            r for r in rows
            if r["forced_closure"] is True
        ]),
        "natural_closure": summarize([
            r for r in rows
            if r["natural_closure"] is True
        ])
    }

paired = {
    (r["dataset_id"], r["profile"]): r
    for r in results
}

def percentile(values, q):

    values = sorted(values)

    pos = q * (len(values)-1)

    lo = math.floor(pos)
    hi = math.ceil(pos)

    return (
        values[lo]
        + (pos-lo)*(values[hi]-values[lo])
    )

def compare(left, right):

    differences = []

    both_correct = 0
    both_wrong = 0
    improved = 0
    worsened = 0

    for row in cohort:

        i = row["dataset_id"]

        a = paired[(i, left)]["correct"]
        b = paired[(i, right)]["correct"]

        differences.append(int(a)-int(b))

        if a and b:
            both_correct += 1
        elif a and not b:
            improved += 1
        elif b and not a:
            worsened += 1
        else:
            both_wrong += 1

    discordant = improved + worsened

    if discordant:

        pvalue = min(
            1.0,
            2 * sum(
                math.comb(discordant, k)
                for k in range(
                    min(improved, worsened)+1
                )
            ) / (2**discordant)
        )

    else:

        pvalue = 1.0

    bootstrap = protocol[
        "paired_difference_interval"
    ]

    rng = random.Random(
        bootstrap["seed"]
    )

    n = len(differences)

    estimates = []

    for _ in range(bootstrap["replicates"]):

        estimates.append(
            sum(
                differences[rng.randrange(n)]
                for _ in range(n)
            ) / n
        )

    return {
        "comparison": f"{left}_vs_{right}",
        "n": n,
        "both_correct": both_correct,
        "both_incorrect": both_wrong,
        "left_only_correct": improved,
        "right_only_correct": worsened,
        "discordant_pairs": discordant,
        "accuracy_difference_pp":
            100 * sum(differences)/n,
        "paired_bootstrap_95_ci_pp": [
            100 * percentile(estimates, 0.025),
            100 * percentile(estimates, 0.975)
        ],
        "exact_mcnemar_p": pvalue
    }

primary = compare("B", "A")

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

for index, result in enumerate(ordered):

    adjusted = min(
        1.0,
        (len(ordered)-index)
        * result["exact_mcnemar_p"]
    )

    previous = max(previous, adjusted)

    result["holm_adjusted_p"] = previous

    result["significant_at_0_05"] = (
        previous < 0.05
    )

primary["significant_at_0_05"] = (
    primary["exact_mcnemar_p"] < 0.05
)

summary = {
    "experiment": "17A",
    "completed_utc": utc(),
    "completed_requests": 800,
    "unique_questions": 200,
    "development_overlap": 0,
    "protocol_sha256": EXPECTED["protocol.json"],
    "execution_script_sha256": sha256(
        Path(__file__)
    ),
    "responses_sha256": sha256(archive),
    "arms": arms,
    "primary_comparison": primary,
    "secondary_comparisons": secondary,
    "total_inference_seconds": sum(
        r["elapsed_seconds"] for r in results
    ),
    "current_session_seconds":
        time.perf_counter()-session_started,
    "server_health_after": get("/health"),
    "clinical_validation": False
}

write_json(
    OUT / "summary.json",
    summary
)

write_json(
    OUT / "progress.json",
    {
        "completed_requests": 800,
        "remaining_requests": 0,
        "status": "COMPLETE",
        "utc": utc()
    }
)

print("\n" + "=" * 72)
print("EXPERIMENT 17A.3")
print("PROSPECTIVE STATISTICAL ANALYSIS")
print("=" * 72)

for p in "ABCD":

    print("\nPROFILE", p)

    print(json.dumps(
        arms[p]["overall"],
        indent=2
    ))

print("\nPRIMARY COMPARISON")

print(json.dumps(primary, indent=2))

print("\nSECONDARY COMPARISONS")

print(json.dumps(secondary, indent=2))

print("\nNON-DENTAL EXPLORATORY ACCURACY")

for p in "ABCD":

    print(
        p,
        json.dumps(
            arms[p]["non_dental_exploratory"]
        )
    )

print("\nSPECIALTY-LEVEL ACCURACY")

for p in "ABCD":

    print("PROFILE", p)

    for subject, metrics in (
        arms[p]["by_subject"].items()
    ):

        print(
            subject,
            metrics["correct"],
            "/",
            metrics["n"]
        )

print("\nTotal inference hours:",
      summary["total_inference_seconds"]/3600)

print("Raw response archive:", archive)
print("Results directory:", OUT)
print("Server health:", summary["server_health_after"])
print("Model reloaded: NO")
print("Server modified: NO")
print("FINAL STATUS: PROSPECTIVE EVALUATION COMPLETE")
