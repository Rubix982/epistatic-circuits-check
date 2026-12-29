"""Gather everything a writeup needs to say how this check was run: results/metadata.json.

Re-run it whenever something changes (it overwrites the file). It records the machine, the
software versions, the exact data and model revisions, the vendored code's commits and our
patch, a fingerprint of every source and result file, the paper we read, the settings and
progress of every run, the scorer checks, and the timestamped events in results/events.jsonl.

    python src/collect_metadata.py
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
HF = Path.home() / ".cache" / "huggingface" / "hub"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def files(folder: Path, pattern: str) -> list:
    return [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p),
             "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")}
            for p in sorted(folder.glob(pattern)) if p.is_file()]


def run_summary(path: Path) -> dict:
    d = json.loads(path.read_text())
    keep = {k: d.get(k) for k in ("card", "seed", "model", "task", "budget_edges", "settings", "search_seconds",
                                  "start_loss", "final_loss", "evaluations", "cache_hits", "jaccard_start_final",
                                  "held_out", "verdict", "generation", "loss")}
    keep["accepted"] = len(d.get("accepted", []))
    if "replay" in d:
        keep["replay"] = {k: v for k, v in d["replay"].items() if k not in ("rows", "pairs")}
    return {k: v for k, v in keep.items() if v is not None}


def main() -> int:
    packages = {}
    for p in ("torch", "transformer-lens", "transformers", "datasets", "numpy", "scipy", "einops",
              "huggingface-hub", "tokenizers", "eap", "MIB-circuit-track"):
        try:
            packages[p] = md.version(p)
        except md.PackageNotFoundError:
            packages[p] = None
    vendor = ROOT / "vendor" / "MIB-circuit-track"
    events = [json.loads(line) for line in (RESULTS / "events.jsonl").read_text().splitlines() if line.strip()] \
        if (RESULTS / "events.jsonl").exists() else []
    paper_pdf = ROOT / "paper" / "2612.35760.pdf"
    meta = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "question": "Card E-001: do edges in GPT-2's IOI circuit lose their value when the rest of the circuit changes?",
        "paper": {"arxiv": "2612.35760", "title": "Evolutionary Search for Epistatic Circuits in LLMs",
                  "pdf_sha256": sha256(paper_pdf) if paper_pdf.exists() else None,
                  "code_released": False},
        "machine": {"cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"),
                    "memory_gb": int(sh("sysctl", "-n", "hw.memsize") or 0) // 2 ** 30,
                    "cores": sh("sysctl", "-n", "hw.ncpu"), "macos": sh("sw_vers", "-productVersion"),
                    "python": platform.python_version(), "device_used": "cpu (Apple GPU checked exact but slower)"},
        "packages": packages,
        "vendored": {"MIB-circuit-track": sh("git", "-C", str(vendor), "rev-parse", "HEAD"),
                     "EAP-IG": sh("git", "-C", str(vendor / "EAP-IG"), "rev-parse", "HEAD"),
                     "patches": files(ROOT / "patches", "*.patch")},
        "data": {"dataset": "mib-bench/ioi",
                 "revision": (HF / "datasets--mib-bench--ioi" / "refs" / "main").read_text().strip()
                 if (HF / "datasets--mib-bench--ioi" / "refs" / "main").exists() else None,
                 "splits_used": {"train": 1000, "test": 1000},
                 "counterfactual": "MIB's: second mention of the subject replaced by the indirect object"},
        "model": {"name": "gpt2-small (TransformerLens HookedTransformer, default weight processing)",
                  "hf_revision": (HF / "models--gpt2" / "refs" / "main").read_text().strip()
                  if (HF / "models--gpt2" / "refs" / "main").exists() else None,
                  "edges": 32491, "config_flags": ["use_split_qkv_input", "use_attn_result", "use_hook_mlp_in"]},
        "warm_start": {"method": "EAP-IG-inputs", "ablation": "patching", "ig_steps": 5, "prompts": 1000,
                       "batch_size": 20, "selection": "top 162 by |score|, unpruned (B = 162)",
                       "seconds": 1500},
        "deviations_from_paper": [
            "Scoring uses our fast scorer (src/fast_eval.py) instead of MIB's evaluate_graph; it matches MIB "
            "prompt by prompt to within 3e-5 on 10 circuits (results/check_fast_eval.json).",
            "CPU instead of a GPU; float32 throughout.",
            "transformer-lens pinned to 3.9.0 (4.x removed HookedTransformer).",
            "EAP-IG's hard-coded device='cuda' patched to the model's device (patches/).",
            "One seed (the paper runs three) and one budget (0.5%); the paper's epistasis analysis used Qwen-2.5-0.5B at 0.1%.",
        ],
        "checks": {p.name: json.loads(p.read_text()) for p in sorted(RESULTS.glob("check_fast_eval*.json"))},
        "runs": {p.name: run_summary(p) for p in sorted(RESULTS.glob("run_seed*.json"))},
        "events": events,
        "documents": [f for f in files(ROOT, "*.md")],
        "source_files": files(ROOT / "src", "*.py"),
        "result_files": files(RESULTS, "*"),
    }
    (RESULTS / "metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"results/metadata.json: {len(meta['runs'])} runs, {len(events)} events, "
          f"{len(meta['source_files'])} source files, {len(meta['result_files'])} result files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
