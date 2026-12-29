"""Build the look-preview page: the same opening and the same chart in three looks.

Every number on the page comes from results/ (seed 0). Run from the project root:
    .venv/bin/python writeup/preview/build_preview.py
Writes writeup/preview/index.html.

Chart colours (close, changed more than 2x, reversed) were checked with the dataviz skill's
validate_palette.js, --mode dark --pairs all, on each look's own ground; all three pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eap.graph import Graph  # noqa: E402

R = ROOT / "results"
run = json.loads((R / "run_seed0.json").read_text())
wiring = {x["k"]: x for x in json.loads((R / "reversal_wiring_seed0.json").read_text())["rows"]}
split = json.loads((R / "split_reversals_seed0.json").read_text())["summary"]

g = Graph.from_json(str(R / "eap_ig_inputs_gpt2_ioi.json"))
fwd, bwd = {}, {g.scores.shape[1] - 1: "output"}
for name, node in g.nodes.items():
    try:
        fwd[g.forward_index(node, attn_slice=False)] = name
    except Exception:
        pass
    try:
        if name.startswith("a"):
            for q, word in (("q", "query"), ("k", "key"), ("v", "value")):
                bwd[g.backward_index(node, qkv=q, attn_slice=False)] = f"{name} {word}"
        elif name != "logits":
            bwd[g.backward_index(node, attn_slice=False)] = name
    except Exception:
        pass


def head(n: str) -> str:
    return n.replace("a", "", 1).replace(".h", ".") if n.startswith("a") else n


def edge(u: int, b: int) -> str:
    return f"{head(fwd[u])} → {head(bwd[b]) if bwd[b] != 'output' else 'output'}"


acc = run["accepted"]
points = []
for x in run["replay"]["rows"]:
    if not x["replayable"]:
        continue
    a = acc[x["k"] - 1]
    points.append({
        "k": x["k"], "gen": a["generation"], "kept": x["accepted_effect"], "start": x["warm_start_effect"],
        "se": x["se"], "kind": x["kind"], "strict": x["strict_reversal"], "same": wiring[x["k"]]["same_wiring"],
        "removed": [edge(*e) for e in a["removed"]],
    })

n = len(points)
strict = sum(p["strict"] for p in points)
held = run["held_out"]
notes = {
    7: f"swap 7 cuts {edge(*acc[6]['removed'][0])}",
    9: f"swap 9 cuts {edge(*acc[8]['removed'][0])}",
    19: f"swap 19 cuts {edge(*acc[18]['removed'][0])}",
}
numbers = {
    "n": n, "strict": strict, "share": round(100 * strict / n), "sign": sum(p["kind"] == "sign" for p in points),
    "close": sum(p["kind"] == "close" for p in points), "magnitude": sum(p["kind"] == "magnitude" for p in points),
    "paper_strict": 24, "paper_n": 167, "paper_share": round(100 * 24 / 167),
    "f0": f"{held['warm_start']['faithfulness']:.3f}", "f1": f"{held['final']['faithfulness']:.3f}",
    "removal_driven": split["removal_driven"], "reversals": split["reversals"],
    "s19_cost": f"{-next(p for p in points if p['k'] == 19)['start']:.3f}",
    "s19_kept": f"{next(p for p in points if p['k'] == 19)['kept']:.4f}",
}
data = {"points": points, "notes": notes, "numbers": numbers}

html = (Path(__file__).parent / "template.html").read_text()
for k, v in numbers.items():
    html = html.replace("{{" + k + "}}", str(v))
html = html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
missing = [part.split("}}")[0] for part in html.split("{{")[1:]]
if missing:
    raise SystemExit(f"unfilled placeholders: {missing}")
(Path(__file__).parent / "index.html").write_text(html)
print(f"wrote writeup/preview/index.html: {n} points, {strict} strict ({numbers['share']}%), "
      f"faithfulness {numbers['f0']} -> {numbers['f1']}")
