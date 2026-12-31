"""For each edge deleted by a reversal that E-007 (switch_off.py) timed, does it have a path into head 10.7 in the
circuit just before swap 7 (S_6)? Asked because swap 7, which cut 10.7's line to the output, is where 30 of seed 0's
31 such deletions stopped mattering. An edge counts if the node it feeds is 10.7, or reaches 10.7 through S_6's edges.

Reads results/run_seed0.json and results/switch_off_seed0.json; writes results/paths_to_107_seed0.json. (Until
2026-12-30 this was an inline script; the "24 of 37" in EXPECTATIONS.md and on the page was read from it.)
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path("results")
HEAD_107 = 138


def node_of_column(c: int):
    """The forward index of the node a backward column feeds (the logits are 'L')."""
    if c == 444:
        return "L"
    layer, r = divmod(c, 37)
    return 1 + layer * 13 + (12 if r == 36 else r % 12)


def reaches(edges, start, goal) -> bool:
    out = {}
    for u, c in edges:
        out.setdefault(u, set()).add(node_of_column(c))
    seen, stack = {start}, [start]
    while stack:
        n = stack.pop()
        if n == goal:
            return True
        for m in out.get(n, ()):
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return False


def main() -> None:
    run = json.loads((R / "run_seed0.json").read_text())
    timed = json.loads((R / "switch_off_seed0.json").read_text())
    S = set(map(tuple, run["start_edges"]))
    for acc in run["accepted"][:6]:
        S = (S - set(map(tuple, acc["removed"]))) | set(map(tuple, acc["added"]))
    rows = []
    for r in timed["rows"]:
        for u, c in r["removed"]:
            t = node_of_column(c)
            rows.append({"k": r["k"], "edge": [u, c], "feeds": t, "path_to_10_7": t == HEAD_107 or (t != "L" and reaches(S, t, HEAD_107))})
    summary = {"edges": len(rows), "with_path": sum(x["path_to_10_7"] for x in rows),
               "head_10_7_outgoing_in_S6": sorted([list(e) for e in S if e[0] == HEAD_107])}
    (R / "paths_to_107_seed0.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(f"{summary['with_path']} of {summary['edges']} deleted edges have a path into 10.7 in S_6")


if __name__ == "__main__":
    main()
