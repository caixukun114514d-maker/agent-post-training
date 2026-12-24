from __future__ import annotations

import json
from pathlib import Path

from agent_posttrain.eval import (
    build_bfcl_official_cli_commands,
    evaluate_bfcl_response_text,
    extract_numeric_answer,
    get_sample_bfcl_ast_tasks,
    parse_bfcl_official_score_csv,
    parse_bfcl_python_call_string,
    parse_gsm8k_gold_answer,
    verify_gsm8k_answer,
    verify_ifeval_constraints,
)


def test_bfcl_call_parser_and_ast_matcher() -> None:
    exp = parse_bfcl_python_call_string("book_flight(origin='SFO', destination='JFK', passengers=2)")
    assert exp.name == "book_flight"
    assert exp.arguments == {"origin": "SFO", "destination": "JFK", "passengers": 2}

    samples = get_sample_bfcl_ast_tasks()
    good_reply = (
        "<think>调用订票工具。</think>\n"
        '<tool_call>{"name": "book_flight", "arguments": {"origin": "SFO", "destination": "JFK", "date": "2026-08-15", "passengers": 2.0}}</tool_call>'
    )
    ok, detail = evaluate_bfcl_response_text(good_reply, samples[1])
    assert ok, detail

    bad_reply = (
        "<think>少填参数。</think>\n"
        '<tool_call>{"name": "book_flight", "arguments": {"origin": "SFO"}}</tool_call>'
    )
    ok_bad, detail_bad = evaluate_bfcl_response_text(bad_reply, samples[1])
    assert not ok_bad
    assert detail_bad["reason"] == "missing_argument"


def test_bfcl_official_csv_parser_and_cli_builder(tmp_path: Path) -> None:
    csv_file = tmp_path / "data_multi_turn.csv"
    csv_file.write_text(
        "Model,Multi Turn Base,Multi Turn Miss Func,Overall Acc\n"
        "Qwen2.5-3B,42.5%,31.0%,36.75%\n",
        encoding="utf-8",
    )
    scores = parse_bfcl_official_score_csv(csv_file)
    assert scores["Multi Turn Base"] == 0.425
    assert scores["Multi Turn Miss Func"] == 0.31
    assert scores["Overall Acc"] == 0.3675

    cmds = build_bfcl_official_cli_commands(model_name="Qwen/Qwen2.5-3B-Instruct")
    assert any("bfcl generate" in c for c in cmds)
    assert any("bfcl evaluate" in c for c in cmds)


def test_gsm8k_and_ifeval_verifiers() -> None:
    assert parse_gsm8k_gold_answer("Step 1: 4*7=28. 50-28=22.\n#### 22") == 22.0
    assert extract_numeric_answer("Final result is \\boxed{1,250.5}") == 1250.5

    ok, pred = verify_gsm8k_answer("<think>计算得 295</think>\n<answer>295</answer>", 295.0)
    assert ok and pred == 295.0

    ok_if, checks = verify_ifeval_constraints(
        '```json\n{"topic": "RLVR", "bullets": ["a", "b"]}\n```',
        {"valid_json": True, "required_keys": ["topic", "bullets"], "must_not_include": ["抱歉"]},
    )
    assert ok_if and all(checks.values())

    ok_fail, checks_fail = verify_ifeval_constraints(
        "抱歉，只有一条要点。\n- 第一条",
        {"min_bullets": 3, "must_include": ["GRPO"], "must_not_include": ["抱歉"]},
    )
    assert not ok_fail
    assert checks_fail["min_bullets"] is False
    assert checks_fail["include:GRPO"] is False
    assert checks_fail["exclude:抱歉"] is False
