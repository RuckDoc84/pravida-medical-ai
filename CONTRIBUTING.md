# Contributing

Use synthetic prompts, a disposable SQLite DB and the mock socket workers for changes. Add a failing regression first, then run the full suite. Report what was run and what was not. In reports, separate tokenizer, mock, real socket, full-model, security and clinical results. Avoid publishing any real patient material, benchmark questions, raw responses, bearer tokens, private URLs, private logs, or local paths. See [SECURITY.md](SECURITY.md) for private security reports.

Please state the objective, baseline, relevant versions and reproducibility steps when proposing a change. For evaluations, document sampling, exclusions, token limits, scoring method, paired uncertainty and contamination risks. Do not imply that formal verification establishes clinical validity of the rules being checked.
