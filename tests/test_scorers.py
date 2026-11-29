"""Tests for official OpenRCA 1.0 scorer (exact regex/±60s/count parity) and RCAEval scorer."""

from __future__ import annotations

import json

import pytest

from rca_eval.evaluators.openrca_scorer import (
    evaluate_openrca_dataset,
    evaluate_openrca_single,
    format_openrca_prediction,
    repair_openrca_prediction_string,
)
from rca_eval.evaluators.rcaeval_scorer import (
    evaluate_rcaeval_dataset,
    evaluate_rcaeval_single,
)
from rca_eval.schema import RootCauseItem

SINGLE_SP = (
    "The only root cause occurrence time is within 1 minutes (i.e., <=1min) of 2021-03-04 14:10:00\n"
    "The only predicted root cause component is cartservice-0\n"
    "The only predicted root cause reason is container CPU load"
)

MULTI_SP = (
    "The 1-th root cause occurrence time is within 1 minutes (i.e., <=1min) of 2021-03-04 14:10:00\n"
    "The 1-th predicted root cause component is cartservice-0\n"
    "The 1-th predicted root cause reason is container CPU load\n"
    "The 2-th root cause occurrence time is within 1 minutes (i.e., <=1min) of 2021-03-04 14:20:00\n"
    "The 2-th predicted root cause component is checkoutservice-0\n"
    "The 2-th predicted root cause reason is container memory load"
)


def test_openrca_exact_key_order_and_scrambled_order_trap():
    # Official regex requires datetime -> component -> reason strictly!
    valid_pred = (
        '{"root cause occurrence datetime": "2021-03-04 14:10:00", '
        '"root cause component": "cartservice-0", '
        '"root cause reason": "container CPU load"}'
    )
    res_ok = evaluate_openrca_single(valid_pred, SINGLE_SP)
    assert res_ok.score == 1.0
    assert res_ok.strict_correct is True
    assert res_ok.component_top1 is True

    # Scrambled key order breaks official OpenRCA regex:
    # 1) reason first -> official regex swallows remaining JSON into 'reason' -> 0.0!
    scrambled_reason_first = (
        '{"root cause reason": "container CPU load", '
        '"root cause component": "cartservice-0", '
        '"root cause occurrence datetime": "2021-03-04 14:10:00"}'
    )
    res_bad0 = evaluate_openrca_single(scrambled_reason_first, SINGLE_SP)
    assert res_bad0.score == 0.0
    assert res_bad0.strict_correct is False
    assert res_bad0.component_hit is False
    assert res_bad0.reason_hit is False
    assert res_bad0.time_hit is False

    # 2) component before datetime -> official regex corrupts datetime & component (0.33, not 1.0!)
    scrambled_pred = (
        '{"root cause component": "cartservice-0", '
        '"root cause occurrence datetime": "2021-03-04 14:10:00", '
        '"root cause reason": "container CPU load"}'
    )
    res_bad = evaluate_openrca_single(scrambled_pred, SINGLE_SP)
    assert res_bad.score == 0.33
    assert res_bad.strict_correct is False
    assert res_bad.component_hit is False
    assert res_bad.time_hit is False

    # 3) Extra key before official keys -> official regex fails to match at all (len == 0, score == 0.0)
    extra_key_pred = (
        '{"confidence": "high", '
        '"root cause occurrence datetime": "2021-03-04 14:10:00", '
        '"root cause component": "cartservice-0", '
        '"root cause reason": "container CPU load"}'
    )
    res_extra = evaluate_openrca_single(extra_key_pred, SINGLE_SP)
    assert res_extra.score == 0.0
    assert res_extra.prediction_length == 0

    # repair_openrca_prediction_string locks key order & strips extra keys -> 1.0!
    assert evaluate_openrca_single(
        repair_openrca_prediction_string(scrambled_reason_first, expected_num_faults=1), SINGLE_SP
    ).score == 1.0
    assert evaluate_openrca_single(
        repair_openrca_prediction_string(scrambled_pred, expected_num_faults=1), SINGLE_SP
    ).score == 1.0
    assert evaluate_openrca_single(
        repair_openrca_prediction_string(extra_key_pred, expected_num_faults=1), SINGLE_SP
    ).score == 1.0


def test_openrca_time_tolerance_60s_boundary():
    # Exactly +60s -> PASS
    pred_60 = format_openrca_prediction(
        [RootCauseItem("cartservice-0", "container CPU load", "2021-03-04 14:11:00")]
    )
    assert evaluate_openrca_single(pred_60, SINGLE_SP).score == 1.0

    # Exactly -60s -> PASS
    pred_neg60 = format_openrca_prediction(
        [RootCauseItem("cartservice-0", "container CPU load", "2021-03-04 14:09:00")]
    )
    assert evaluate_openrca_single(pred_neg60, SINGLE_SP).score == 1.0

    # +61s -> TIME FAILS (2/3 = 0.67)
    pred_61 = format_openrca_prediction(
        [RootCauseItem("cartservice-0", "container CPU load", "2021-03-04 14:11:01")]
    )
    res_61 = evaluate_openrca_single(pred_61, SINGLE_SP)
    assert res_61.score == 0.67
    assert res_61.strict_correct is False
    assert res_61.time_hit is False
    assert res_61.component_hit is True
    assert res_61.reason_hit is True


def test_openrca_fault_count_mismatch_yields_zero():
    # Predicting 2 faults for a 1-fault case -> strictly 0.0 (not even partial credit)
    pred_two = format_openrca_prediction(
        [
            RootCauseItem("cartservice-0", "container CPU load", "2021-03-04 14:10:00"),
            RootCauseItem("checkoutservice-0", "container memory load", "2021-03-04 14:20:00"),
        ]
    )
    res = evaluate_openrca_single(pred_two, SINGLE_SP)
    assert res.score == 0.0
    assert res.prediction_length == 2
    assert res.scoringpoints_length == 1

    # Reconciling fault count via format_openrca_prediction fixes it!
    reconciled = format_openrca_prediction(
        [
            RootCauseItem("cartservice-0", "container CPU load", "2021-03-04 14:10:00"),
            RootCauseItem("checkoutservice-0", "container memory load", "2021-03-04 14:20:00"),
        ],
        expected_num_faults=1,
    )
    assert evaluate_openrca_single(reconciled, SINGLE_SP).score == 1.0


def test_openrca_multi_fault_permutation_and_dataset_tiers():
    # Swapped order of 2 faults must still achieve 1.0 via itertools.permutations
    swapped_two = format_openrca_prediction(
        [
            RootCauseItem("checkoutservice-0", "container memory load", "2021-03-04 14:20:30"),
            RootCauseItem("cartservice-0", "container CPU load", "2021-03-04 14:09:45"),
        ],
        expected_num_faults=2,
    )
    res_multi = evaluate_openrca_single(swapped_two, MULTI_SP)
    assert res_multi.score == 1.0
    assert res_multi.strict_correct is True

    # Partial single-fault prediction (component right, reason wrong, time right -> 0.67)
    partial_one = format_openrca_prediction(
        [RootCauseItem("cartservice-0", "WRONG_REASON", "2021-03-04 14:10:00")]
    )
    ds_res = evaluate_openrca_dataset(
        predictions=[partial_one, swapped_two],
        scoring_points_list=[SINGLE_SP, MULTI_SP],
        task_indices=["task_2", "task_7"],
    )
    assert ds_res.total == 2
    assert ds_res.strict_accuracy == pytest.approx(0.5)
    assert ds_res.partial_accuracy == pytest.approx((0.67 + 1.0) / 2.0)
    assert ds_res.component_top1 == pytest.approx(1.0)
    assert ds_res.by_difficulty["easy"]["strict_accuracy"] == 0.0
    assert ds_res.by_difficulty["hard"]["strict_accuracy"] == 1.0


def test_openrca_subset_asked_fields_key_order():
    sp_comp_only = "The only predicted root cause component is cartservice-0"
    formatted = format_openrca_prediction(
        [RootCauseItem(component="cartservice-0")],
        expected_num_faults=1,
        asked_fields=["component"],
    )
    assert list(json.loads(formatted).keys()) == ["root cause component"]
    assert evaluate_openrca_single(formatted, sp_comp_only).score == 1.0


def test_rcaeval_scorer_ac_at_k_and_avg_at_5():
    r1 = evaluate_rcaeval_single(["carts_cpu", "orders", "payment"], "carts")
    assert r1.rank == 1
    assert r1.ac_at_1 == 1.0
    assert r1.ac_at_3 == 1.0
    assert r1.ac_at_5 == 1.0
    assert r1.avg_at_5 == 1.0

    # Rank 3 -> AC@1=0, AC@3=1, AC@5=1, Avg@5=(0+0+1+1+1)/5 = 0.6
    r2 = evaluate_rcaeval_single(["front-end", "front-end_cpu", "orders", "carts"], "carts")
    assert r2.rank == 3  # deduplicated front-end!
    assert r2.ac_at_1 == 0.0
    assert r2.ac_at_3 == 1.0
    assert r2.ac_at_5 == 1.0
    assert r2.avg_at_5 == pytest.approx(0.6)

    ds = evaluate_rcaeval_dataset(
        predictions=[["carts", "orders"], ["orders", "payment", "shipping", "user", "carts"]],
        ground_truths=["carts", "carts"],
        fault_types=["cpu", "delay"],
    )
    assert ds.ac_at_1 == pytest.approx(0.5)
    assert ds.ac_at_3 == pytest.approx(0.5)
    assert ds.ac_at_5 == pytest.approx(1.0)
    assert ds.by_fault_type["cpu"]["ac_at_1"] == 1.0
    assert ds.by_fault_type["delay"]["ac_at_5"] == 1.0
