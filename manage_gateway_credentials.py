"""Manage local gateway state. New bearer values are printed once, to a TTY only."""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

from gateway_security import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    command = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "list", "status"):
        command.add_parser(name)
    issue = command.add_parser("issue")
    issue.add_argument("--requests", type=int, default=1000)
    issue.add_argument("--inputs", type=int, default=8_000_000)
    issue.add_argument("--completions", type=int, default=2_000_000)
    rotate = command.add_parser("rotate")
    rotate.add_argument("id")
    for entry in (issue, rotate):
        entry.add_argument("--valid-seconds", type=int, default=7 * 86400)
    command.add_parser("revoke").add_argument("id")
    clear = command.add_parser("clear")
    clear.add_argument("id")
    clear.add_argument("--confirmed-backend-idle", action="store_true", required=True)
    opts = parser.parse_args()
    os.umask(0o077)
    if opts.command in ("issue", "rotate") and not sys.stdout.isatty():
        parser.error(
            "Run credential issuance directly in a trusted terminal, not through a pipe or capture"
        )
    try:
        if opts.command == "init":
            Store.initialize(opts.db)
            return 0
        store = Store(opts.db)
        if opts.command == "issue":
            cid, bearer = store.issue(opts.valid_seconds, opts.requests, opts.inputs, opts.completions)
            print("Credential ID:", cid, "\nOne-time bearer:", bearer, flush=True)
        elif opts.command == "rotate":
            cid, bearer = store.rotate(opts.id, opts.valid_seconds)
            print("Credential ID:", cid, "\nOne-time bearer:", bearer, flush=True)
        elif opts.command == "revoke":
            store.revoke(opts.id)
        elif opts.command == "clear":
            store.clear_offline(opts.id)
        elif opts.command == "status":
            print(json.dumps(store.status(), indent=2))
        else:
            print(json.dumps(store.credentials(), indent=2))
    except (OSError, sqlite3.Error, ValueError):
        print(
            "Operation refused: check the ID, parameters, state permissions, and gateway process status.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
