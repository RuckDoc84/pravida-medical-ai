from __future__ import annotations

from pathlib import Path


def _f(x, d=3):
    return "n/a" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def markdown(result: dict, manifest: dict) -> str:
    L = [
        f"# {result['experiment_id']} — {result['benchmark']} ({manifest['purpose']})",
        "",
        f"- manifest_sha256: `{result['manifest_sha256']}`",
        f"- cohort: n={manifest['cohort']['n']}, ids_sha256 `{manifest['cohort']['ids_sha256']}`",
        f"- template: {manifest['template']['id']} v{manifest['template']['version']} (`{manifest['template']['sha256'][:12]}`)",
        f"- parser v{manifest['parser']['version']}; primary = {manifest['stats_plan']['primary_parser']} (ITT)",
        "",
        "| profile | n | completed | missing | truncated | acc (primary) | Wilson 95% | bootstrap 95% | parse strict/cons/expl | median latency s | mean compl. tokens |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p, s in result["per_profile"].items():
        pa = s["parseability"]
        L.append(
            f"| {p} | {s['n_cohort']} | {s['n_completed']} | {s['n_missing']} | {s['n_truncated']} | {_f(s['accuracy_primary'])} | "
            f"{_f(s['wilson95'][0])}–{_f(s['wilson95'][1])} | {_f(s['bootstrap95'][0])}–{_f(s['bootstrap95'][1])} | "
            f"{_f(pa['strict'], 2)}/{_f(pa['conservative'], 2)}/{_f(pa['exploratory'], 2)} | "
            f"{_f(s['latency_s']['median'] if s['latency_s'] else None, 2)} | {_f(s['completion_tokens']['mean'] if s['completion_tokens'] else None, 1)} |"
        )
    if result["benchmark"] == "pubmedqa":
        L += ["", "## PubMedQA class metrics (primary parser)", ""]
        for p, s in result["per_profile"].items():
            cm = s["class_metrics"]
            L.append(
                f"**{p}** macro-F1 {_f(cm['macro_f1'])}, balanced acc {_f(cm['balanced_accuracy'])}; sensitivity "
                + ", ".join(
                    f"{c} {_f(v['sensitivity'])} (n={v['support']})" for c, v in cm["per_class"].items()
                )
            )
            L.append("")
            L.append("| gold \\ pred | " + " | ".join(next(iter(cm["confusion"].values())).keys()) + " |")
            L.append("|---" * (1 + len(next(iter(cm["confusion"].values())))) + "|")
            for g, row in cm["confusion"].items():
                L.append(f"| {g} | " + " | ".join(str(v) for v in row.values()) + " |")
            L.append("")
    if result["comparisons"]:
        L += [
            "",
            "## Paired comparisons (prespecified family, Holm-adjusted)",
            "",
            "| comparison | diff | paired bootstrap 95% | McNemar a_only/b_only | p | p_holm |",
            "|---|---|---|---|---|---|",
        ]
        for k, c in result["comparisons"].items():
            pb, mc = c["paired_bootstrap"], c["mcnemar"]
            L.append(
                f"| {k} | {_f(pb['diff'])} | {_f(pb['ci'][0])}–{_f(pb['ci'][1])} | {mc['a_only']}/{mc['b_only']} | {_f(mc['p'], 4)} | {_f(c['holm']['p_holm'], 4)} |"
            )
    L += [
        "",
        "_Development/pilot results are for protocol validation only and are not benchmark claims._"
        if manifest["purpose"] != "test"
        else "",
    ]
    return "\n".join(L) + "\n"


def write(result: dict, manifest: dict, out_dir: Path):
    from .io import write_json, write_jsonl

    out_dir = Path(out_dir)
    agg = {k: v for k, v in result.items() if k != "item_rows"}
    write_json(out_dir / "aggregate.json", agg)
    write_jsonl(out_dir / "item_scores.jsonl", result["item_rows"])  # contains gold labels -> internal only
    (out_dir / "REPORT.md").write_text(markdown(result, manifest), encoding="utf-8")
