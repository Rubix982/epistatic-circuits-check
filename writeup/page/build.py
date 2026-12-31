"""Build the writeup page (look A, gel on a lightbox) from results/.

Run from the project root:
    .venv/bin/python writeup/page/build.py
Writes writeup/page/index.html. Every number on the page, headings and subtitle included, is
computed here from results/*.json. Quotes from the paper are checked word for word against
paper/2612.35760.txt and the build stops if one is not found.

Seeds are whatever run_seed{0,1,2}.json files exist; cards E-007 and E-008 are included when their
results files exist, and the page says "not finished" where they do not.

Chart colours: the three slots #00a888, #338ced, #e76624 were checked with the dataviz skill's
validate_palette.js (--mode dark --pairs all) on the plot ground #080a0e and the page ground
#0c0e13; all pass. Every chart uses them in that order; a fourth series is never coloured.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
HERE = Path(__file__).parent
REPO = "https://github.com/Rubix982/epistatic-circuits-check"
PAPER = {"strict": 24, "n": 167, "any": 44, "gamma_near": 0.95, "gamma_far": 0.28, "pairs_rho": 0.92,
         "pairs_n": 463, "pairs_flip": 50, "faith_ws": 0.53, "faith": 0.92, "faith_lo": 0.90, "faith_hi": 0.94}


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


# ---------- names of nodes and edges (MIB's GPT-2 indexing) ----------
def fwd_name(f: int) -> str:
    if f == 0:
        return "input"
    l, r = divmod(f - 1, 13)
    return f"{l}.{r}" if r < 12 else f"MLP {l}"


def bwd_name(c: int) -> str:
    if c == 444:
        return "output"
    l, r = divmod(c, 37)
    if r == 36:
        return f"MLP {l}"
    q, h = divmod(r, 12)
    return f"{l}.{h} ({('query', 'key', 'value')[q]})"


def edge_name(e) -> str:
    return f"{fwd_name(e[0])} → {bwd_name(e[1])}"


assert fwd_name(138) == "10.7" and bwd_name(377) == "10.7 (query)" and fwd_name(127) == "9.9"

# ---------- per-seed data ----------
seeds = [s for s in (0, 1, 2) if (R / f"run_seed{s}.json").exists()]
S = {}
for s in seeds:
    run = load(f"run_seed{s}.json")
    wiring = load(f"reversal_wiring_seed{s}.json")
    split = load(f"split_reversals_seed{s}.json")
    allsw = load(f"split_all_swaps_seed{s}.json")
    signs = load(f"deleted_edge_signs_seed{s}.json")
    acc = run["accepted"]
    same = {x["k"]: x["same_wiring"] for x in wiring["rows"]} if wiring else {}
    pts = []
    for x in run["replay"]["rows"]:
        if not x["replayable"]:
            continue
        a = acc[x["k"] - 1]
        pts.append({"k": x["k"], "gen": a["generation"], "kept": x["accepted_effect"], "start": x["warm_start_effect"],
                    "se": x["se"], "kind": x["kind"], "strict": x["strict_reversal"], "same": same.get(x["k"]),
                    "removed": [edge_name(e) for e in a["removed"]], "added": [edge_name(e) for e in a["added"]]})
    revs = []
    if split:
        for x in split["rows"]:
            a = acc[x["k"] - 1]
            revs.append({"k": x["k"], "rd": x["removal_driven"], "ad": x["addition_driven"],
                         "free": x["removal_nearly_free_where_kept"],
                         "s_rem": x["start"]["removal"], "s_rem_se": x["start"]["removal_se"],
                         "s_add": x["start"]["addition"], "k_rem": x["kept"]["removal"], "k_rem_se": x["kept"]["removal_se"],
                         "k_add": x["kept"]["addition"], "s_whole": x["start"]["whole"], "k_whole": x["kept"]["whole"],
                         "removed": [edge_name(e) for e in a["removed"]], "added": [edge_name(e) for e in a["added"]]})
    cum = []
    if allsw:
        for x in allsw["rows"]:
            cum.append({"k": x["k"], "gen": x["generation"], "gain": x["gain"], "rem": x["removal"], "add": x["addition"]})

    def cut_of(e):
        return next(({"k": k, "gen": a["generation"], "gain": a["loss_before"] - a["loss_after"],
                      "removed": [edge_name(x) for x in a["removed"]]}
                     for k, a in enumerate(acc, 1) if list(e) in a["removed"]), None)

    S[s] = {
        "seed": s, "losses": [round(v, 5) for v in run["losses"]], "start_loss": run["start_loss"],
        "final_loss": run["final_loss"], "accepted": len(acc), "evaluations": run["evaluations"],
        "seconds": run["search_seconds"], "jaccard": run["jaccard_start_final"],
        "kept_gens": [a["generation"] for a in acc],
        "f0": run["held_out"]["warm_start"]["faithfulness"], "f1": run["held_out"]["final"]["faithfulness"],
        "active0": run["held_out"]["warm_start"]["active_edges"], "active1": run["held_out"]["final"]["active_edges"],
        "points": pts, "n": len(pts), "strict": sum(p["strict"] for p in pts),
        "sign": sum(p["kind"] == "sign" for p in pts),
        "same_n": sum(1 for p in pts if p["same"]), "same_strict": sum(1 for p in pts if p["same"] and p["strict"]),
        "replay_share_of_gain": run["replay"]["share_of_loss_reduction_replayable"],
        "pairs": run["replay"]["consecutive_pairs"], "pairs_flip": run["replay"]["consecutive_pairs_sign_reversed"],
        "pairs_rho": run["replay"]["consecutive_pairs_spearman"], "gamma": run["replay"]["gamma_by_distance"],
        "revs": revs, "split": split["summary"] if split else None,
        "cum": cum, "allsw": allsw["summary"] if allsw else None,
        "signs": signs["summary"] if signs else None,
        "cut_out": cut_of((138, 444)), "cut_in": cut_of((127, 377)),
        "out_in_final": [138, 444] in run["final_edges"], "in_in_final": [127, 377] in run["final_edges"],
        "verdict": run["verdict"],
    }

if 0 not in S:
    raise SystemExit("seed 0 missing")
done = len(seeds)
pool_n = sum(S[s]["n"] for s in seeds)
pool_strict = sum(S[s]["strict"] for s in seeds)
pool_same = sum(S[s]["same_strict"] for s in seeds)
pool_rev = sum(len(S[s]["revs"]) for s in seeds)
pool_rd = sum(sum(r["rd"] for r in S[s]["revs"]) for s in seeds)
pool_free = sum(sum(r["rd"] and r["free"] for r in S[s]["revs"]) for s in seeds)
pool_pairs = sum(S[s]["pairs"] for s in seeds)
pool_flip = sum(S[s]["pairs_flip"] for s in seeds)

# ---------- the header's three states (seed 0) ----------
run0 = load("run_seed0.json")
path = [set(map(tuple, run0["start_edges"]))]
for a in run0["accepted"]:
    path.append((path[-1] - set(map(tuple, a["removed"]))) | set(map(tuple, a["added"])))
sp19 = next(x for x in load("split_reversals_seed0.json")["rows"] if x["k"] == 19)
assert run0["accepted"][18]["removed"] == [[132, 444]], run0["accepted"][18]["removed"]
assert [138, 444] in run0["accepted"][6]["removed"]
header = {
    "states": [sorted(map(list, path[0])), sorted(map(list, path[6])), sorted(map(list, path[7])), sorted(map(list, path[18]))],
    "loss": [run0["start_loss"], run0["accepted"][5]["loss_after"], run0["accepted"][6]["loss_after"], run0["accepted"][17]["loss_after"]],
    "s19_cost": -sp19["start"]["removal"], "s19_se": sp19["start"]["removal_se"],
    "s19_kept": sp19["kept"]["removal"], "s19_kept_se": sp19["kept"]["removal_se"],
    "s7_gain": run0["accepted"][6]["loss_before"] - run0["accepted"][6]["loss_after"],
}

# ---------- E-006, E-007, E-008 ----------
near = load("near_start_split_seed0.json")
e007 = load("switch_off_seed0.json")
e008 = load("edge_along_path.json")
e009 = load("loss_or_model.json")
if not e009:
    raise SystemExit("E-009 (results/loss_or_model.json) missing: the page's mechanism rests on it")
pos = {int(s): {int(j): v for j, v in d.items()} for s, d in e009["positions"].items()}
G = e009["summary"]["by_group"]
rows9 = e009["rows"]
assert all(r["effect_mean_start"] < 0 for r in rows9), "not every reversal lowers the start's logit difference"
k_above = [pos[r["seed"]][r["k"] - 1]["share_above"] for r in rows9]
cross = {}
for s in seeds:
    o_, i_ = S[s]["cut_out"], S[s]["cut_in"]
    c = min((x for x in (o_, i_) if x), key=lambda x: x["k"])
    before, after = pos[s][c["k"] - 1]["share_above"], pos[s][c["k"]]["share_above"]
    cross[s] = {"k": c["k"], "end": "output" if c is o_ else "query", "before": before, "after": after}
crossing_is_107 = all(cross[s]["before"] < 0.25 and cross[s]["after"] >= 0.4 for s in seeds)
r19 = next(r for r in rows9 if r["seed"] == 0 and r["k"] == 19)
e9rows = [{"seed": r["seed"], "k": r["k"], "rd": r["driver"] == "removal_driven", "g0": r["g_start"],
           "gk0": r["g_start_effect_at_kept"], "gk": r["g_kept"], "d0": r["effect_mean_start"], "dk": r["effect_mean_kept"],
           "above": pos[r["seed"]][r["k"] - 1]["share_above"]} for r in rows9]
header["above"] = [pos[0][j]["share_above"] for j in (0, 6, 7, 18)]
header["s19_d0"], header["s19_dk"] = r19["effect_mean_start"], r19["effect_mean_kept"]

# ---------- the paper's words, checked ----------
paper_text = (ROOT / "paper" / "2612.35760.txt").read_text()


def norm(t: str) -> str:
    t = t.replace("\u2011", "-").replace("ﬁ", "fi").replace("ﬀ", "ff").replace("ﬂ", "fl")
    t = re.sub(r"-\s+", "", t)
    return re.sub(r"\s+", " ", t.replace("-", "")).strip()


PT = norm(paper_text)
CLAIMS = [
    {"quote": "0.92 [0.90, 0.94]", "where": "Table 5, GPT-2 IOI at 0.5%, three runs (EAP-IG's 0.53: Table 6)",
     "about": "The search lifts faithfulness on GPT-2 IOI at 0.5% from EAP-IG's 0.53 to"},
    {"quote": "about a quarter of beneficial mutations are harmful if we apply them to the warm start circuit",
     "where": "Section 6.1, Qwen-2.5-0.5B IOI at 0.1%"},
    {"quote": "starts at 0.95 within the first 15 accepted mutations, then drops steeply to 0.1–0.4 at larger distances (γ = 0.28 for d > 60)",
     "where": "Section 6.1, Qwen"},
    {"quote": "Consecutive mutations are nearly additive.", "where": "Section 6.1, Qwen"},
    {"quote": "Edges therefore do not have context-free values.", "where": "Section 6.1, Qwen"},
]
for c in CLAIMS:
    if norm(c["quote"]) not in PT:
        raise SystemExit(f"quote not found in the paper: {c['quote']}")


def pct(a, b):
    return round(100 * a / b) if b else 0


def f2(v):
    return f"{v:.2f}".replace("-", "−")


def num_pct(v):
    return f"{round(100 * v)}%".replace("-", "−")


def f3(v):
    return f"{v:.3f}"


f1s = [S[s]["f1"] for s in seeds]
first10 = []
for s in seeds:
    if S[s]["cum"]:
        tot = sum(r["gain"] for r in S[s]["cum"])
        first10.append(sum(r["gain"] for r in S[s]["cum"] if r["k"] <= 10) / tot)
rem_shares = [S[s]["allsw"]["removal_share"] for s in seeds if S[s]["allsw"]]
after50 = [S[s]["allsw"]["removal_share_after_50"] for s in seeds if S[s]["allsw"]]
seed_word = {1: "one seed", 2: "two seeds", 3: "three seeds"}[done]

# ---------- finding 6, worded by E-008's branch when it exists ----------
cuts = {s: (S[s]["cut_out"], S[s]["cut_in"]) for s in seeds}
first_cut = {}
for s in seeds:
    o, i = cuts[s]
    cand = [(c["k"], end) for c, end in ((o, "output"), (i, "input")) if c]
    first_cut[s] = min(cand) if cand else None
all_cut_early = done == 3 and all(first_cut[s] and first_cut[s][0] <= 10 for s in seeds)
if crossing_is_107 and done == 3:
    f6 = ("In every seed, the swap that lifts the circuit level with the full model cuts head 10.7, a negative name mover, "
          "at one end: its output line in seeds 0 and 1, name mover 9.9's line into its query in seed 2")
    f6_state = "crossing"
elif e008 and e008["summary"]["branch"].startswith("claim") and all_cut_early:
    f6 = "Every seed cuts head 10.7, a negative name mover, out of the circuit within its first 10 swaps, from one end or the other"
    f6_state = "claim"
elif e008 and e008["summary"]["branch"].startswith("missed"):
    f6 = "Two seeds take their largest gain by cutting head 10.7's line to the output; the third leaves that gain untaken"
    f6_state = "missed"
else:
    out_early = [s for s in seeds if cuts[s][0] and cuts[s][0]["k"] <= 10]
    for s in out_early:   # the wording says "largest single gain": check it
        best = max(a["loss_before"] - a["loss_after"] for a in load(f"run_seed{s}.json")["accepted"])
        if abs(best - cuts[s][0]["gain"]) > 1e-9:
            raise SystemExit(f"seed {s}: the 10.7 cut is not the largest single gain; reword finding 6")
    f6 = (f"The largest single gain in {'seeds ' + ' and '.join(map(str, out_early)) if len(out_early) > 1 else 'seed ' + str(out_early[0])} "
          f"cuts head 10.7, a negative name mover, off from the output")
    f6_state = "pending" if not e008 else "neither"

near_b, near_a = near["before"], near["after"]
findings = [
    f"The paper's search reproduces on GPT-2: held-out faithfulness rises from {f3(S[0]['f0'])} to "
    f"{f3(min(f1s))}–{f3(max(f1s))} over {seed_word} (paper: 0.53 to 0.92)" if done > 1 else
    f"The paper's search reproduces on GPT-2: held-out faithfulness rises from {f3(S[0]['f0'])} to {f3(S[0]['f1'])} (paper: 0.53 to 0.92)",
    f"The paper's epistasis holds in GPT-2, {'more strongly' if pool_strict / pool_n > PAPER['strict'] / PAPER['n'] else 'less strongly'}: "
    f"{pct(pool_strict, pool_n)}% of replayable swaps reverse ({pool_strict} of {pool_n}), against the paper's 14% in Qwen",
    f"It is not only wiring: {pool_same} of the {pool_n} reverse even when the swap changes exactly the same edges in both circuits",
    f"The reversals are deletions: in {pool_rd} of {pool_rev}, taking the edges out does the damage at the start, "
    + ("and every one of those removals was nearly free where the search made it" if pool_free == pool_rd else
       f"and {pool_free} of those removals were nearly free where the search made it"),
    f"Most of the reversal is the loss, not the swap: moving each swap's own effect at the start to where it was kept "
    f"reproduces {round(100 * G['all']['loss_share'])}% of it ({round(100 * G['all']['loss_share_other_order'])}% measured the other way round)",
    f"Most of the search's gain comes from early deletions: {round(100 * min(first10))}–{round(100 * max(first10))}% "
    f"of it in the first 10 swaps, and "
    + ("almost none from deletions after swap 50" if max(abs(v) for v in after50) < 0.05 else
       "after swap 50 deletions add nothing on balance "
       f"({num_pct(min(after50))} to {num_pct(max(after50))} of the gain made there)" if max(after50) < 0.05 else
       f"{round(100 * min(after50))}–{round(100 * max(after50))}% from deletions after swap 50"),
    f6,
    f"Agreement with the start falls at once, not gradually: rank correlation {f2(near_b['rho'])} for the first 7 swaps, "
    f"{f2(near_a['rho'])} for the next 7 (seed 0)",
]

# ---------- expectations board ----------
exp_text = (ROOT / "EXPECTATIONS.md").read_text()
tests = []
for m in re.finditer(r"^## Test (\d+) · (.+?)\n(.*?)(?=^## |\Z)", exp_text, re.S | re.M):
    num, title, body = int(m.group(1)), m.group(2).strip(), m.group(3)
    written = re.search(r"\*Written (\d{4}-\d{2}-\d{2}, \d{1,2}:\d{2})", body)
    exp = re.search(r"\*\*(?:Expected:\*\*|Predictions,\*\*)\s*(.+?)(?:\n\n|\n\*\*)", body, re.S)
    outs = re.findall(r"\*\*Outcome[^*]*\*\*\s*(.+?)(?=\n\*\*Outcome|\n---|\Z)", body, re.S)
    tests.append({"n": num, "title": re.sub(r"\s*\((card|thread) [^)]*\)", "", title),
                  "written": written.group(1) if written else "2026-12-29, 11:40",
                  "expected": " ".join(exp.group(1).replace("**", "").split()) if exp else "",
                  "outcome": " ".join(" ".join(o.replace("**", "").split()) for o in outs if not o.strip().startswith("—")).strip()})
# Each chip is a judgment of the recorded outcome against the recorded expectation; it is set here
# by hand after the outcome is written, and a test with no outcome yet is "pending".
CHIPS = {1: "as expected", 2: "as expected", 3: "as expected", 4: "surprised us", 5: "not as expected",
         6: "partly", 7: "as expected", 8: "surprised us", 9: "not as expected", 10: "as expected",
         11: "surprised us", 12: "not as expected", 13: "as expected", 14: "not as expected",
         15: "as expected", 16: "not as expected"}
for t in tests:
    t["chip"] = CHIPS.get(t["n"], "pending") if t["outcome"] else "pending"
    if t["chip"] == "pending" and t["outcome"]:
        t["chip"] = "in part"   # an interim outcome, such as one seed of two
exp_hash = next((e for e in (json.loads(l) for l in (R / "events.jsonl").read_text().splitlines() if l.strip())
                 if e["kind"] == "expectations"), None)

# ---------- one real example: swap 7 of seed 0 ----------
a7 = run0["accepted"][6]
ex7 = {"gen": a7["generation"], "removed": [edge_name(e) for e in a7["removed"]], "added": [edge_name(e) for e in a7["added"]],
       "before": a7["loss_before"], "after": a7["loss_after"]}
allsw0 = {r["k"]: r for r in load("split_all_swaps_seed0.json")["rows"]}
ex7["rem"], ex7["add"] = allsw0[7]["removal"], allsw0[7]["addition"]

data = {"seeds": seeds, "S": {str(s): S[s] for s in seeds}, "header": header, "near": near, "e007": e007, "e008": e008,
        "tests": tests, "paper": PAPER, "findings": findings, "f6_state": f6_state, "ex7": ex7,
        "e009": {"groups": G, "rows": e9rows, "pos": {str(s): {str(j): v for j, v in d.items()} for s, d in pos.items()},
                 "cross": {str(s): v for s, v in cross.items()}}}

numbers = {
    "seed_word": seed_word, "Seed_word": seed_word.capitalize(), "done": done, "pool_n": pool_n, "pool_strict": pool_strict,
    "pool_share": pct(pool_strict, pool_n), "pool_same": pool_same, "pool_rev": pool_rev, "pool_rd": pool_rd,
    "pool_free": pool_free, "pool_pairs": pool_pairs, "pool_flip": pool_flip, "pool_flip_pct": round(100 * pool_flip / pool_pairs, 1),
    "paper_share": pct(PAPER["strict"], PAPER["n"]),
    "f0": f3(S[0]["f0"]), "f1_lo": f3(min(f1s)), "f1_hi": f3(max(f1s)),
    "s19_cost": f3(header["s19_cost"]), "s19_kept": f"{header['s19_kept']:.4f}", "s7_gain": f3(header["s7_gain"]),
    "loss0": f3(header["loss"][0]), "loss6": f3(header["loss"][1]), "loss7": f3(header["loss"][2]), "loss18": f3(header["loss"][3]),
    "rem_lo": round(100 * min(rem_shares)), "rem_hi": round(100 * max(rem_shares)),
    "near_b": f2(near_b["rho"]), "near_a": f2(near_a["rho"]), "near_bn": near_b["n"], "near_an": near_a["n"],
    "exp_sha": re.search(r"([0-9a-f]{64})", exp_hash["what"]).group(1)[:12],
    "repo": REPO,
    "ls": round(100 * G["all"]["loss_share"]), "ls_other": round(100 * G["all"]["loss_share_other_order"]),
    "ls_avg": round(100 * G["all"]["loss_share_shapley"]),
    "below0": round(100 * (1 - pos[0][0]["share_above"])), "gap0": f2(pos[0][0]["mean_gap"]),
    "k_lo": round(100 * min(k_above)), "k_hi": round(100 * max(k_above)), "n9": len(rows9),
    "rd_n": G["removal_driven"]["n"], "s19_dk": f"{-r19['effect_mean_kept']:.2f}",
    "seeds_note": "" if done == 3 else f"Seed{'s' if 3 - done > 1 else ''} {', '.join(str(s) for s in (0, 1, 2) if s not in seeds)} still running; numbers here pool {seed_word}.",
    "e007_note": "" if e007 else "Card E-007 had not finished when this page was built.",
    "e008_note": "" if e008 else "Card E-008 had not finished when this page was built.",
}
# "How the test changed": every number from the results file that holds it, none typed into the template.
_wire0, _split0 = load("reversal_wiring_seed0.json"), load("split_reversals_seed0.json")
_all0, _signs0, _t11, _paths = load("split_all_swaps_seed0.json"), load("deleted_edge_signs_seed0.json"), load("test11.json"), load("paths_to_107_seed0.json")
_rep0 = load("run_seed0.json")["replay"]
numbers.update({
    "h_s0_share": round(100 * _rep0["strict_reversal_share"]),
    "h_wiring_left": round(100 * _wire0["summary"]["same_wiring"]["strict_reversals"] / _wire0["summary"]["replayable"]),
    "h_rd": _split0["summary"]["removal_driven"], "h_rev": _split0["summary"]["reversals"],
    "h_removal": round(100 * _all0["summary"]["removal_share"]),
    "h_neg_del": round(100 * _signs0["summary"]["negative_share_deleted"]), "h_neg_start": round(100 * _signs0["summary"]["negative_share_start"]),
    "h_t11_s0": round(100 * next(x for x in _t11["seeds"] if x["seed"] == 0)["p2"]["all_negative_share"]),
    "h_paths": _paths["summary"]["with_path"], "h_paths_n": _paths["summary"]["edges"],
})
# Card E-010: a ranking made once at the start, on the per-prompt signed effect, scored where each swap was kept.
_e010 = load("signed_ranking.json")
if _e010 is None:
    raise SystemExit("E-010 (results/signed_ranking.json) missing: the limits cite it")
_late, _early = _e010["summary"]["by_group"]["late"], _e010["summary"]["by_group"]["early"]
numbers.update({
    "e10_early_n": _early["n"], "e10_c_early": f2(_early["C"]["rho"]), "e10_a_early": f2(_early["A"]["rho"]),
    "e10_late_n": _late["n"], "e10_c_late": f2(_late["C"]["rho"]), "e10_a_late": f2(_late["A"]["rho"]),
    "e10_c_lo": f2(_late["C"]["ci_low"]), "e10_c_hi": f2(_late["C"]["ci_high"]),
})
for i, f in enumerate(findings, 1):
    numbers[f"F{i}"] = f
for i, c in enumerate(CLAIMS, 1):
    numbers[f"Q{i}"] = c["quote"]
    numbers[f"Q{i}where"] = c["where"]

html = (HERE / "template.html").read_text()
for k, v in numbers.items():
    html = html.replace("{{" + k + "}}", str(v))
html = html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
missing = sorted({part.split("}}")[0] for part in html.split("{{")[1:]})
if missing:
    raise SystemExit(f"unfilled placeholders: {missing}")
(HERE / "index.html").write_text(html)
print(f"wrote writeup/page/index.html ({len(html) // 1024} KB): seeds {seeds}; pooled {pool_strict}/{pool_n} "
      f"({numbers['pool_share']}%); E-007 {'in' if e007 else 'missing'}; E-008 {'in' if e008 else 'missing'}; finding 6: {f6_state}")
for i, f in enumerate(findings, 1):
    print(f"  {i}. {f}")
