"""
Tests for the IR metrics, verified against hand-computed values.

A metrics module is the one place where a silent bug is most dangerous: it
produces plausible-looking numbers that are simply wrong, and every downstream
conclusion inherits the error. Every expected value below is derived by hand in
the comment beside it rather than by running the code.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import (  # noqa: E402
    aggregate,
    average_precision,
    dcg_at_k,
    evaluate_query,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k(["a", "b", "c"], {"a", "b", "c"}, 3) == 1.0

    def test_none_relevant(self):
        assert precision_at_k(["x", "y"], {"a"}, 2) == 0.0

    def test_half_relevant(self):
        # top-4 = [a,x,b,y]; a and b relevant -> 2/4
        assert precision_at_k(["a", "x", "b", "y"], {"a", "b"}, 4) == 0.5

    def test_denominator_is_k_not_list_length(self):
        # Only 2 docs returned but k=10 -> 2/10, penalising under-retrieval.
        assert precision_at_k(["a", "b"], {"a", "b"}, 10) == pytest.approx(0.2)

    def test_k_zero_is_zero_not_error(self):
        assert precision_at_k(["a"], {"a"}, 0) == 0.0


class TestRecallAtK:
    def test_finds_all(self):
        assert recall_at_k(["a", "b"], {"a", "b"}, 5) == 1.0

    def test_finds_one_of_four(self):
        assert recall_at_k(["a", "z"], {"a", "b", "c", "d"}, 2) == 0.25

    def test_cutoff_excludes_later_hit(self):
        # relevant doc sits at rank 3, cutoff is 2 -> not found
        assert recall_at_k(["x", "y", "a"], {"a"}, 2) == 0.0
        assert recall_at_k(["x", "y", "a"], {"a"}, 3) == 1.0

    def test_empty_relevant_set_is_zero(self):
        assert recall_at_k(["a"], set(), 5) == 0.0

    def test_empty_retrieved(self):
        assert recall_at_k([], {"a"}, 5) == 0.0


class TestHitRate:
    def test_hit(self):
        assert hit_rate_at_k(["x", "a"], {"a"}, 2) == 1.0

    def test_miss_due_to_cutoff(self):
        assert hit_rate_at_k(["x", "a"], {"a"}, 1) == 0.0


class TestReciprocalRank:
    def test_first_position(self):
        assert reciprocal_rank(["a", "b"], {"a"}) == 1.0

    def test_third_position(self):
        assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)

    def test_no_hit(self):
        assert reciprocal_rank(["x", "y"], {"a"}) == 0.0

    def test_uses_first_hit_only(self):
        # hits at ranks 2 and 3; MRR uses rank 2 -> 0.5
        assert reciprocal_rank(["x", "a", "b"], {"a", "b"}) == 0.5


class TestAveragePrecision:
    def test_perfect_ranking(self):
        # hits at 1,2 -> (1/1 + 2/2)/2 = 1.0
        assert average_precision(["a", "b", "x"], {"a", "b"}) == 1.0

    def test_hand_computed_interleaved(self):
        # ranked [a,x,b,y], relevant {a,b}
        # hit@1: 1/1 = 1.0 ; hit@3: 2/3 = 0.666...
        # AP = (1.0 + 0.6667) / 2 = 0.83333
        assert average_precision(["a", "x", "b", "y"], {"a", "b"}) == pytest.approx(
            (1.0 + 2 / 3) / 2
        )

    def test_missing_relevant_doc_lowers_score(self):
        # only 1 of 2 relevant found, at rank 1 -> (1/1)/2 = 0.5
        assert average_precision(["a", "x"], {"a", "b"}) == 0.5

    def test_no_relevant(self):
        assert average_precision(["a"], set()) == 0.0


class TestDCGAndNDCG:
    def test_dcg_hand_computed(self):
        # gains [1,1] -> 1/log2(2) + 1/log2(3) = 1.0 + 0.63093
        assert dcg_at_k([1.0, 1.0], 2) == pytest.approx(1.0 + 1 / math.log2(3))

    def test_ndcg_perfect_is_one(self):
        assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)

    def test_ndcg_reversed_is_less_than_one(self):
        # single relevant doc at rank 2: DCG = 1/log2(3), ideal = 1.0
        assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(1 / math.log2(3))

    def test_ndcg_zero_when_nothing_found(self):
        assert ndcg_at_k(["x", "y"], {"a"}, 2) == 0.0

    def test_ndcg_respects_graded_relevance(self):
        # graded gains: putting the gain-3 doc first must beat putting it second
        graded = {"a": 3.0, "b": 1.0}
        better = ndcg_at_k(["a", "b"], graded, 2)
        worse = ndcg_at_k(["b", "a"], graded, 2)
        assert better > worse
        assert better == pytest.approx(1.0)

    def test_ndcg_is_rank_sensitive_unlike_recall(self):
        """The distinction that justifies reporting both."""
        r_first = recall_at_k(["a", "x", "y"], {"a"}, 3)
        r_last = recall_at_k(["x", "y", "a"], {"a"}, 3)
        assert r_first == r_last == 1.0          # recall cannot tell these apart
        assert ndcg_at_k(["a", "x", "y"], {"a"}, 3) > ndcg_at_k(["x", "y", "a"], {"a"}, 3)


class TestEvaluateQuery:
    def test_emits_all_expected_keys(self):
        m = evaluate_query(["a", "b", "c"], {"a"}, (1, 3))
        for key in ("precision@1", "recall@1", "ndcg@1", "hit_rate@3", "mrr", "ap"):
            assert key in m

    def test_counts_are_recorded(self):
        m = evaluate_query(["a", "b"], {"a", "z"}, (1,))
        assert m["n_retrieved"] == 2
        assert m["n_relevant"] == 2

    def test_perfect_retrieval_scores_one(self):
        m = evaluate_query(["a"], {"a"}, (1,))
        assert m["recall@1"] == 1.0
        assert m["mrr"] == 1.0
        assert m["ndcg@1"] == pytest.approx(1.0)


class TestAggregate:
    def test_macro_average(self):
        out = aggregate([{"recall@5": 1.0}, {"recall@5": 0.0}])
        assert out["recall@5"] == 0.5

    def test_empty_input(self):
        assert aggregate([]) == {}

    def test_missing_key_treated_as_zero(self):
        # second query lacks the key -> (1.0 + 0)/2
        assert aggregate([{"mrr": 1.0}, {"ap": 0.5}])["mrr"] == 0.5

    def test_is_macro_not_micro(self):
        """A query with many relevant docs must not dominate the mean."""
        heavy = {"recall@5": 0.0, "n_relevant": 100.0}
        light = {"recall@5": 1.0, "n_relevant": 1.0}
        # macro average is a plain mean over queries, ignoring n_relevant
        assert aggregate([heavy, light])["recall@5"] == 0.5


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
