"""Lightweight CLI for scoring text or JSONL records with pplx-decider-flash-v1.3 in MLX."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .engine import DEFAULT_REPO_ID, MLXPplxDecider

PRESET_RUBRICS: dict[str, dict[str, Any]] = {
    "decisions": {
        "type": "score",
        "instructions": (
            "Rate how strongly this multi-speaker excerpt reaches, proposes, evaluates, or settles "
            "a concrete group decision (choosing design features, specs, prices, materials, budget, "
            "options, or plans). Count proposals and weighing of specific options as well as final "
            "agreements. Do NOT count pure greetings, jokes, or meta-chatter about meeting logistics."
        ),
        "criteria": [
            "0 - None: ordinary chatter, greetings, status updates, or jokes with no decision content.",
            "1 - Mild option mention: passing suggestion or vague preference without active weighing.",
            "2 - Active decision point: proposing concrete options, weighing trade-offs, or converging on a choice.",
            "3 - Clear decision settled: explicit group agreement, locked choice, or finalized specification.",
        ],
    },
    "problems_blockers": {
        "type": "score",
        "instructions": (
            "Rate how strongly this multi-speaker excerpt surfaces, discusses, or struggles with a "
            "concrete problem, blocker, constraint, missing information, tool/technical failure, "
            "cost/resource limit, usability flaw, or unresolved dilemma that impedes progress."
        ),
        "criteria": [
            "0 - None: smooth discussion, settled progress, routine presentation, or playful banter with no real obstacle.",
            "1 - Minor caveat: brief passing concern or easily handled detail without a real blocker.",
            "2 - Clear problem or unresolved dilemma: explicit difficulty, constraint, or competing options.",
            "3 - Major blocker or deadlock: serious obstacle, resource conflict, critical gap, or inability to decide.",
        ],
    },
    "commitments": {
        "type": "score",
        "instructions": (
            "Rate how strongly this multi-speaker excerpt establishes a concrete post-conversation "
            "commitment, deliverable, follow-up task, or action item to be performed after the "
            "conversation ends. Exclude in-meeting procedural remarks like 'next slide'."
        ),
        "criteria": [
            "0 - None: no post-conversation follow-up, or only in-meeting procedural remarks.",
            "1 - Soft or unowned intention: vague wish with no concrete deliverable or owner.",
            "2 - Concrete follow-up: specific task or deliverable assigned to or accepted by someone.",
            "3 - Firm commitment: unambiguous promise or deliverable with clear owner and specifics/deadline.",
        ],
    },
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Score text or JSONL records locally with pplx-decider-flash-v1.3 MLX.")
    ap.add_argument("--model", default=DEFAULT_REPO_ID, help="Local model directory or Hugging Face repo ID")
    ap.add_argument("--text", default="", help="Single state text to score")
    ap.add_argument("--jsonl", type=Path, default=None, help="Input JSONL file with a `text` field per line")
    ap.add_argument("--text-field", default="text", help="JSON field name containing state text")
    ap.add_argument(
        "--rubrics",
        default="decisions,problems_blockers,commitments",
        help="Comma-separated preset rubric names (decisions, problems_blockers, commitments)",
    )
    ap.add_argument("--questions-json", type=Path, default=None, help="Optional JSON file with custom question list")
    ap.add_argument("--mode", choices=["isolated", "separate"], default="isolated")
    ap.add_argument("--mlx-mem-limit-gib", type=float, default=8.0)
    ap.add_argument("--watchdog-abort-gib", type=float, default=10.5)
    args = ap.parse_args()

    if not args.text and args.jsonl is None:
        ap.error("Provide either --text or --jsonl")

    if args.questions_json is not None:
        questions = json.loads(args.questions_json.read_text(encoding="utf-8"))
        q_names = [q.get("id", f"q{i}") for i, q in enumerate(questions)]
    else:
        q_names = [k.strip() for k in args.rubrics.split(",") if k.strip()]
        unknown = [k for k in q_names if k not in PRESET_RUBRICS]
        if unknown:
            ap.error(f"Unknown preset rubrics: {unknown}. Choose from {sorted(PRESET_RUBRICS)}")
        questions = [PRESET_RUBRICS[k] for k in q_names]

    decider = MLXPplxDecider(
        args.model,
        mlx_mem_limit_gib=args.mlx_mem_limit_gib,
        watchdog_abort_gib=args.watchdog_abort_gib,
    )
    try:
        if args.text:
            ans = decider.decide(args.text, questions, mode=args.mode)
            print(json.dumps(dict(zip(q_names, ans)), indent=2))
            return

        if args.jsonl is None:
            raise RuntimeError("Missing --jsonl path")
        for line in args.jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ans = decider.decide(str(row[args.text_field]), questions, mode=args.mode)
            out = {**row, "decider_answers": dict(zip(q_names, ans))}
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
    finally:
        decider.close()


if __name__ == "__main__":
    main()
