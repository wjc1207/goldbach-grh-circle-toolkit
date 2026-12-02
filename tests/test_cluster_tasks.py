#!/usr/bin/env python3
"""Tests for scripts/cluster_tasks.py -- shape masking and clustering (no network).

The value of the tool is entirely in the mask: two statements must land in one bucket
exactly when they differ only in numeric constants. The case worth pinning is the
power literal, because ``(10 : ℝ) ^ (15 : ℕ)`` contains ``(15 : ℕ)`` and a naive
number sweep would read the exponent 15 as a bound.

Run from the repository root:
  python -m unittest discover -s tests -p test_cluster_tasks.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import cluster_tasks as ct  # noqa: E402


class MaskStatementTest(unittest.TestCase):
    def test_empty_statement_has_no_shape(self):
        self.assertEqual(ct.mask_statement(""), "")
        self.assertEqual(ct.mask_statement("   "), "")

    def test_same_shape_different_constants(self):
        a = "∀ x, 10 ^ 12 < x → |psi x - x| ≤ 0.94 * sqrt x"
        b = "∀ x, 10 ^ 12 < x → |psi x - x| ≤ 0.98 * sqrt x"
        self.assertEqual(ct.mask_statement(a), ct.mask_statement(b))

    def test_different_shape_is_not_merged(self):
        a = "∀ x, 10 ^ 12 < x → |psi x - x| ≤ 0.94 * sqrt x"
        b = "∀ x, ∀ y, x < y → |psi x - x| ≤ 0.94 * sqrt x"
        self.assertNotEqual(ct.mask_statement(a), ct.mask_statement(b))

    def test_power_in_the_conclusion_is_collapsed(self):
        """`(10 : ℝ) ^ (15 : ℕ)` contains `(15 : ℕ)`; the exponent is not a bound."""
        a = "∀ x, 1 ≤ x → P x ≤ (10 : ℝ) ^ (15 : ℕ)"
        b = "∀ x, 1 ≤ x → P x ≤ (10 : ℝ) ^ (16 : ℕ)"
        self.assertEqual(ct.mask_statement(a), ct.mask_statement(b))


    def test_binder_numbering_does_not_split_a_family(self):
        """The same claim with one extra auxiliary binding is still the same claim."""
        a = "∀ x1 x2, x1 ≤ x2 → P x1 x2 ≤ (n : ℝ) / 18432"
        b = "∀ x1 x2, x1 ≤ x2 → P x1 x2 ≤ (n : ℝ) / 16000"
        self.assertEqual(ct.mask_statement(a), ct.mask_statement(b))
        c = "∀ x1 x2 x3, x1 ≤ x2 → Q x1 x2 x3 → P x1 x2 ≤ 1"
        d = "∀ x1 x2 x3 x4, x1 ≤ x2 → R x1 x2 x3 x4 → P x1 x2 ≤ 2"
        self.assertNotEqual(ct.mask_statement(c), ct.mask_statement(d),
                            "a genuinely different statement must stay separate")

    def test_guard_ranges_are_not_masked(self):
        """Two different ranges are two different statements, exponents or not.

        `10^14 ≤ x ≤ 10^17` and `10^15 ≤ x ≤ 10^19` differ only in numbers, but
        proving one says nothing about the other -- masking the guard would invent a
        family that does not exist.
        """
        a = "∀ x, (10 : ℝ) ^ (14 : ℕ) ≤ x → x ≤ (10 : ℝ) ^ (17 : ℕ) → P x"
        b = "∀ x, (10 : ℝ) ^ (15 : ℕ) ≤ x → x ≤ (10 : ℝ) ^ (19 : ℕ) → P x"
        self.assertNotEqual(ct.mask_statement(a), ct.mask_statement(b))

    def test_a_guard_constant_is_preserved_too(self):
        a = "∀ x, 3 ≤ x → x ≤ 51 → P x"
        b = "∀ x, 3 ≤ x → x ≤ 52 → P x"
        self.assertNotEqual(ct.mask_statement(a), ct.mask_statement(b))

    def test_a_denominator_difference_is_ignored(self):
        a = "∀ n, m (B n) (F n) ≤ (n : ℝ) / 18432"
        b = "∀ n, m (B n) (F n) ≤ (n : ℝ) / 16000"
        self.assertEqual(ct.mask_statement(a), ct.mask_statement(b))


class ClusterTest(unittest.TestCase):
    def test_singletons_are_dropped(self):
        records = [
            {"id": "a", "points": 5, "statement": "∀ x, x ≤ 1"},
            {"id": "b", "points": 5, "statement": "∀ y, y ≤ 2"},
        ]
        self.assertEqual(ct.cluster(records), [])

    def test_members_are_grouped_and_points_summed(self):
        records = [
            {"id": "tight", "points": 11, "statement": "∀ n, f n ≤ n / 18432"},
            {"id": "loose", "points": 13, "statement": "∀ n, f n ≤ n / 16000"},
            {"id": "other", "points": 7, "statement": "∀ k, g k ≤ k"},
        ]
        clusters = ct.cluster(records)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["ids"], ["tight", "loose"])
        self.assertEqual(clusters[0]["points"], 24)

    def test_records_without_statement_are_skipped(self):
        records = [
            {"id": "hidden-1", "points": 9, "statement": ""},
            {"id": "hidden-2", "points": 9, "statement": ""},
        ]
        self.assertEqual(ct.cluster(records), [])

    def test_clusters_sorted_by_total_points(self):
        records = [
            {"id": "a1", "points": 100, "statement": "∀ n, f n ≤ n / 1"},
            {"id": "a2", "points": 100, "statement": "∀ n, f n ≤ n / 2"},
            {"id": "b1", "points": 4, "statement": "∀ k, g k ≤ k"},
            {"id": "b2", "points": 4, "statement": "∀ k, g k ≤ k"},
        ]
        clusters = ct.cluster(records)
        self.assertEqual([c["points"] for c in clusters], [200, 8])


class ErrorPathTest(unittest.TestCase):
    """The failure path matters as much as the happy path here.

    A clustering tool that turns "I could not read the desk" into an empty cluster list
    is worse than no tool, because an empty list reads as "no families exist".
    """

    def test_main_rejects_max_pages_zero(self):
        self.assertEqual(ct.main(["--max-pages", "0"]), 2)

    def test_fetch_page_warns_and_returns_empty_on_network_failure(self):
        import urllib.error

        calls = []

        def boom(*_args, **_kwargs):
            calls.append(1)
            raise urllib.error.URLError("synthetic")

        original = ct.urllib.request.urlopen
        original_sleep = ct.time.sleep
        ct.urllib.request.urlopen = boom
        ct.time.sleep = lambda _s: None
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                page = ct.fetch_page(0, free_only=False, retries=2)
        finally:
            ct.urllib.request.urlopen = original
            ct.time.sleep = original_sleep

        self.assertEqual(page, [])
        self.assertEqual(len(calls), 2, "the retry budget should be honoured")
        self.assertIn("warning", err.getvalue())
        self.assertIn("URLError", err.getvalue())


class RateLimitTest(unittest.TestCase):
    """A 429 must never be reported as "this task has no statement".

    The two facts look identical in the output -- an empty string -- but only one of
    them means the clusters below are complete. The desk does answer 429 to bursts, so
    this is the failure a real run actually hits.
    """

    def test_fetch_statement_raises_after_backing_off(self):
        import urllib.error

        calls = []

        def throttled(*_args, **_kwargs):
            calls.append(1)
            raise urllib.error.HTTPError("url", 429, "Too Many Requests", {}, io.BytesIO(b""))

        original_open, original_sleep = ct.urllib.request.urlopen, ct.time.sleep
        ct.urllib.request.urlopen, ct.time.sleep = throttled, lambda _s: None
        try:
            with self.assertRaises(ct.RateLimited):
                ct.fetch_statement("L-goldbach-cut-0000")
        finally:
            ct.urllib.request.urlopen, ct.time.sleep = original_open, original_sleep
        self.assertEqual(len(calls), len(ct.RATE_LIMIT_SLEEP),
                         "every backoff step should be used before giving up")

    def test_fetch_statement_returns_empty_for_a_hidden_statement(self):
        payload = {"id": "x"}  # no "statement" key at all

        class _Response:
            def __init__(self, body):
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def read(self):
                return self._body.encode("utf-8")

        original_open = ct.urllib.request.urlopen
        ct.urllib.request.urlopen = lambda *_a, **_k: _Response(json.dumps(payload))
        try:
            self.assertEqual(ct.fetch_statement("L-goldbach-cut-0000"), "")
        finally:
            ct.urllib.request.urlopen = original_open

    def test_collect_counts_rate_limited_separately(self):
        records = [{"id": "a"}, {"id": "b"}, {"id": "c"}]

        def fake_fetch(task_id):
            if task_id == "a":
                return "∀ x, x ≤ 1"
            if task_id == "b":
                raise ct.RateLimited(task_id)
            return ""

        original_pages, original_fetch = ct.fetch_page, ct.fetch_statement
        ct.fetch_page = lambda *_a, **_k: [
            {"id": "a", "points": 1}, {"id": "b", "points": 1}, {"id": "c", "points": 1}]
        ct.fetch_statement = fake_fetch
        try:
            got, hidden, limited = ct.collect(max_pages=1, free_only=False, max_tasks=3, workers=1)
        finally:
            ct.fetch_page, ct.fetch_statement = original_pages, original_fetch

        self.assertEqual(len(got), 3)
        self.assertEqual(hidden, 1, "only the genuinely absent statement counts as hidden")
        self.assertEqual(limited, 1, "the 429 must be counted on its own")


if __name__ == "__main__":
    unittest.main()
