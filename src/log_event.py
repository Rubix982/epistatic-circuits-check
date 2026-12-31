"""Append one event to results/events.jsonl, with the time taken from the clock.

    python3 src/log_event.py KIND "WHAT HAPPENED" [--source PATH] [--hash FILE] [--events PATH]
    python3 src/log_event.py --now

Every event used to be appended by hand, time included, and on 2026-12-31 a card was closed at "22:05" when the clock
said 21:59. Here the time is never typed: the event gets the minute it was logged (approx: false), and the same stamp
is printed in both forms the project's files use ("2026-12-31T21:59" for events, "2026-12-31, 21:59" for "Written ..."
lines in EXPECTATIONS.md and closing lines in CARD.md), so the card and the log can't disagree. --now prints the stamp
without logging anything.

An "expectations" event records EXPECTATIONS.md's SHA-256 as it stands, so the writeup can show the expectations were
written before the results (--hash FILE records another file's). Kinds already in this log: start, read, decision,
setup, problem, measurement, build, check, run, progress, thread, expectations, milestone, analysis, card, result,
outcome, observation, housekeeping, correction; a new kind is accepted and named on the way in.
Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

KINDS = {"start", "read", "decision", "setup", "problem", "measurement", "build", "check", "run", "progress", "thread",
         "expectations", "milestone", "analysis", "card", "result", "outcome", "observation", "housekeeping",
         "correction"}


def stamp(now: datetime | None = None) -> tuple[str, str]:
    now = (now or datetime.now()).replace(second=0, microsecond=0)
    return now.strftime("%Y-%m-%dT%H:%M"), now.strftime("%Y-%m-%d, %H:%M")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(kind: str, what: str, source: str | None = None, hash_file: str | None = None,
        events: Path = Path("results/events.jsonl"), now: datetime | None = None) -> dict:
    at, _ = stamp(now)
    event = {"at": at, "approx": False, "kind": kind, "what": what}
    if kind == "expectations" and hash_file is None:
        hash_file = "EXPECTATIONS.md"
    if hash_file:
        event["sha256"] = sha256(Path(hash_file))
        source = source or hash_file
    if source:
        event["source"] = source
    events.parent.mkdir(parents=True, exist_ok=True)
    with events.open("a") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "--now":
        print("\n".join(stamp()))
        return 0
    flag = lambda k: argv[argv.index(k) + 1] if k in argv else None
    rest = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or not argv[i - 1].startswith("--"))]
    if len(rest) < 2:
        print("give a kind and what happened, e.g. log_event.py result \"E-010 closed on the fails branch\"")
        return 1
    kind, what = rest[0], rest[1]
    if kind not in KINDS:
        print(f"note: \"{kind}\" is a new kind of event in this log")
    e = log(kind, what, flag("--source"), flag("--hash"), Path(flag("--events") or "results/events.jsonl"))
    print(e["at"])
    print(stamp(datetime.strptime(e["at"], "%Y-%m-%dT%H:%M"))[1])
    if "sha256" in e:
        print(f"sha256 {e['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
