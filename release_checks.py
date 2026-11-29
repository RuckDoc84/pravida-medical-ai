"""Verify relative documentation links and capture the locked environment's OSV results."""

import argparse
import json
import re
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def docs():
    pages = [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "benchmarks").rglob("*.md")]
    missing = []
    for page in sorted(pages):
        for target in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if target.startswith(("#", "https://", "http://", "mailto:")):
                continue
            file = target.split("#", 1)[0]
            if not (page.parent / file).exists():
                missing.append((str(page.relative_to(ROOT)), file))
    if missing:
        raise SystemExit(f"Unresolved documentation links: {missing}")
    print(f"Documentation links passed: {len(pages)} pages")


def advisory_audit():
    packages = sorted((d.metadata["Name"], d.version) for d in metadata.distributions())
    queries = [{"package": {"name": name, "ecosystem": "PyPI"}, "version": ver} for name, ver in packages]
    request = Request(
        "https://api.osv.dev/v1/querybatch",
        data=json.dumps({"queries": queries}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=40) as r:
        data = json.load(r)["results"]
    if len(data) != len(packages) or any(row.get("next_page_token") for row in data):
        raise ValueError("Incomplete advisory results")
    assessments = [
        {"name": name, "version": version, "advisories": result.get("vulns", [])}
        for (name, version), result in zip(packages, data, strict=True)
    ]
    print(
        json.dumps(
            {
                "queried_at": datetime.now(UTC).isoformat(),
                "database": "OSV",
                "package_count": len(packages),
                "results": assessments,
            },
            indent=2,
        )
    )
    return any(row["advisories"] for row in assessments)


def scan_findings(path):
    """Allow only reviewed, exact fingerprint candidates in their named files."""
    baseline = json.loads((ROOT / ".github" / "reviewed-hash-findings.json").read_text())
    scan = json.loads(path.read_text())
    unreviewed = []
    for filename, candidates in scan["results"].items():
        for hit in candidates:
            if hit["type"] != "Hex High Entropy String" or hit["hashed_secret"] not in baseline.get(
                filename, []
            ):
                unreviewed.append((filename, hit["type"], hit["line_number"]))
    if unreviewed:
        raise SystemExit(f"Unreviewed secret findings: {unreviewed}")
    print(
        f"Secret scan passed; {sum(map(len, scan['results'].values()))} exact artifact fingerprints reviewed"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("docs", "advisory-audit", "secrets"))
    parser.add_argument("--findings", type=Path)
    args = parser.parse_args()
    if args.mode == "docs":
        docs()
    elif args.mode == "secrets":
        if args.findings is None:
            parser.error("--findings required for secrets")
        scan_findings(args.findings)
    else:
        raise SystemExit(advisory_audit())
