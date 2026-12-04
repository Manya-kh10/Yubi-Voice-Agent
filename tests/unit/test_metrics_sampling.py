from __future__ import annotations

import math

import pytest

from auditor.metrics import (
    RuleScore,
    clopper_pearson_lower,
    clopper_pearson_upper,
    expected_calibration_error,
    micro_average,
    percentiles,
    score_rules,
    wilson_interval,
)
from auditor.sampling import ReviewItem, estimate_miss_rate, sample_key, stratum_of


def test_wilson_interval_brackets_the_estimate():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_interval_narrows_with_more_data():
    narrow = wilson_interval(900, 1000)
    wide = wilson_interval(9, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_clopper_pearson_bounds_are_ordered_and_exact_at_the_edges():
    assert clopper_pearson_upper(0, 100) < 0.05
    assert clopper_pearson_upper(100, 100) == 1.0
    assert clopper_pearson_lower(0, 100) == 0.0
    assert clopper_pearson_lower(5, 100) < 0.05 < clopper_pearson_upper(5, 100)


def test_clopper_pearson_upper_is_monotone_in_alpha():
    assert clopper_pearson_upper(2, 50, 0.01) > clopper_pearson_upper(2, 50, 0.05)


def test_score_rules_counts_tp_fp_fn():
    pairs = [({"A"}, {"A"}), ({"A"}, {"B"}), (set(), {"B"}), ({"B"}, set())]
    scores = score_rules(pairs, ["A", "B"])
    assert (scores["A"].tp, scores["A"].fp, scores["A"].fn) == (1, 0, 1)
    assert (scores["B"].tp, scores["B"].fp, scores["B"].fn) == (0, 2, 1)
    assert scores["A"].support == 2


def test_rule_score_handles_empty_denominators():
    s = RuleScore("Z")
    assert math.isnan(s.precision) and math.isnan(s.recall) and math.isnan(s.f1)


def test_micro_average_matches_hand_computation():
    scores = score_rules([({"A"}, {"A"}), ({"B"}, set())], ["A", "B"])
    micro = micro_average(scores)
    assert micro["tp"] == 1 and micro["fn"] == 1 and micro["recall"] == 0.5


def test_perfect_calibration_has_zero_ece():
    probs = [0.05] * 100 + [0.95] * 100
    labels = [0] * 95 + [1] * 5 + [1] * 95 + [0] * 5
    ece, table = expected_calibration_error(probs, labels)
    assert ece < 1e-9
    assert sum(row.get("n", 0) for row in table) == 200


def test_overconfident_model_has_large_ece():
    ece, _ = expected_calibration_error([0.99] * 100, [0] * 100)
    assert ece > 0.9


def test_percentiles_are_observed_values():
    out = percentiles(list(range(1, 101)))
    assert out["p50"] in range(1, 101)
    assert out["p99"] == 99 or out["p99"] == 100
    assert out["max"] == 100 and out["n"] == 100


def test_percentiles_of_empty_sample_are_nan():
    out = percentiles([])
    assert math.isnan(out["p50"])


def test_stratum_assignment_prefers_what_the_system_believed():
    assert stratum_of(True, True, 0.9) == "tier0_critical"
    assert stratum_of(False, True, 0.9) == "flagged_noncritical"
    assert stratum_of(False, False, 0.05) == "clean_confident_clean"
    assert stratum_of(False, False, 0.5) == "clean_uncertain"
    assert stratum_of(False, False, 1.0) == "clean_high"


def test_sample_key_is_deterministic_and_in_range():
    a, b = sample_key("call-1"), sample_key("call-1")
    assert a == b and 0.0 <= a < 1.0
    assert sample_key("call-1") != sample_key("call-2")


def test_miss_rate_estimate_is_zero_when_nothing_is_missed():
    items = [
        ReviewItem(f"c{i}", flagged_critical=True, flagged_any=True, max_score=0.9,
                   truly_critical=True)
        for i in range(500)
    ]
    est = estimate_miss_rate(items, per_stratum=100)
    assert est.miss_rate == 0.0
    assert 0.0 < est.miss_rate_upper95 < 0.05
    assert est.recall_lower95 > 0.95


def test_miss_rate_estimate_detects_a_hidden_miss_population():
    # Half the population is a confidently-clean stratum that is in fact dirty.
    good = [
        ReviewItem(f"g{i}", True, True, 0.9, True) for i in range(500)
    ]
    hidden = [
        ReviewItem(f"h{i}", False, False, 0.01, True) for i in range(500)
    ]
    est = estimate_miss_rate(good + hidden, per_stratum=100)
    assert est.miss_rate == pytest.approx(0.5, abs=0.01)
    assert est.recall_lower95 < 0.6
    names = {s.name for s in est.strata}
    assert "clean_confident_clean" in names


def test_upper_bound_is_above_the_point_estimate():
    items = [ReviewItem(f"c{i}", False, False, 0.1, i % 50 == 0) for i in range(1000)]
    est = estimate_miss_rate(items, per_stratum=200)
    assert est.miss_rate_upper95 >= est.miss_rate
    assert est.per_stratum_alpha <= est.alpha
