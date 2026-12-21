"""Pure-CPU unit tests for Protocol V4 encoding, decision formatting, and isolated attention mask."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from pplx_decider_mlx.engine import MLXPplxDecider, ProtocolV4Encoder, format_decision_answer


def test_question_options_all_types() -> None:
    keys, descs = ProtocolV4Encoder.question_options(
        {"type": "choice", "criteria": {"billing": "Charges", "support": None}}
    )
    assert keys == ["billing", "support"]
    assert descs == ["billing: Charges", "support"]

    keys_s, descs_s = ProtocolV4Encoder.question_options(
        {"type": "score", "criteria": ["0 - None", "1 - Mild", "2 - High"]}
    )
    assert keys_s == ["0", "1", "2"]
    assert len(descs_s) == 3

    keys_n, descs_n = ProtocolV4Encoder.question_options({"type": "noul"})
    assert keys_n == ["false", "true"]
    assert len(descs_n) == 2


def test_format_decision_answer_score_noul_choice() -> None:
    q_score = {"type": "score", "criteria": ["0", "1", "2", "3"]}
    ans_s = format_decision_answer(q_score, np.array([0.0, 0.0, 0.0, 10.0]), temperature=1.0)
    assert ans_s["type"] == "score"
    assert abs(sum(ans_s["probs_list"]) - 1.0) < 1e-5
    assert ans_s["score"] > 2.95
    assert 0.0 <= ans_s["norm_score"] <= 1.0

    q_noul = {"type": "noul"}
    ans_n = format_decision_answer(q_noul, np.array([-2.0, 2.0]), temperature=1.0)
    assert ans_n["type"] == "noul"
    assert math.isclose(ans_n["margin"], 4.0, rel_tol=1e-6)
    assert ans_n["prob"] > 0.98

    q_choice = {"type": "choice", "criteria": {"a": "A", "b": "B", "c": "C"}}
    ans_c = format_decision_answer(q_choice, np.array([0.1, 5.0, 0.2]), temperature=1.33)
    assert ans_c["choice"] == "b"
    assert abs(sum(ans_c["probabilities"].values()) - 1.0) < 1e-5


def test_isolated_mask_blocks_cross_question_attention() -> None:
    # Context: [0, 4), Q0: [4, 7), Q1: [7, 10)
    mask_mx = MLXPplxDecider._build_isolated_mask(total_len=10, ctx_len=4, blocks=[(4, 7), (7, 10)])
    m = np.asarray(mask_mx)[0, 0]
    assert m.shape == (10, 10)

    # Context queries attend everything
    assert bool(np.all(m[:4, :]))
    # Q0 attends context [0:4] and Q0 [4:7], NEVER Q1 [7:10]
    assert bool(np.all(m[4:7, :7]))
    assert not bool(np.any(m[4:7, 7:10]))
    # Q1 attends context [0:4] and Q1 [7:10], NEVER Q0 [4:7]
    assert bool(np.all(m[7:10, :4]))
    assert not bool(np.any(m[7:10, 4:7]))
    assert bool(np.all(m[7:10, 7:10]))


def test_repo_has_no_local_private_paths() -> None:
    root = Path(__file__).resolve().parents[1] / "src"
    forbidden = ("/Volumes/", "davidmease", "candor", "conversation-corpus")
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8").lower()
        for bad in forbidden:
            assert bad.lower() not in txt, f"Found {bad!r} in {p}"
