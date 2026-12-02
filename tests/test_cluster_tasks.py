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

    def test_power_is_collapsed_before_masking(self):
        """`(10 : ℝ) ^ (10 : ℕ)` and `(10 : ℝ) ^ (15 : ℕ)` must not differ."""
        a = "∀ x, (10 : ℝ) ^ (10 : ℕ) ≤ x → x ≤ (10 : ℝ) ^ (15 : ℕ) → P x"
        b = "∀ x, (10 : ℝ) ^ (10 : ℕ) ≤ x → x ≤ (10 : ℝ) ^ (16 : ℕ) → P x"
        self.assertEqual(ct.mask_statement(a), ct.mask_statement(b))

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


if __name__ == "__main__":
    unittest.main()
