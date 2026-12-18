# SPDX-License-Identifier: MIT
"""The landing cards and the two trends pages use the same token denominator."""

from datetime import date, timedelta
import unittest
from xml.etree import ElementTree

from scripts.openrouter.analysis import analyze
from scripts.openrouter.attention import analyze_attention, COLORS
from scripts.openrouter.trend_views import ATTENTION, HYBRIDS, snapshot, thumbnail


class TrendViewTests(unittest.TestCase):
    def setUp(self):
        self.end = date(2026, 12, 17)
        self.rows = [
            {"date": str(self.end - timedelta(days=d)), "model_permaslug": model, "total_tokens": count}
            for d in range(60) for model, count in [
                ("v/sparse", 45), ("v/linear", 25), ("v/unknown", 20), ("other", 10)
            ]
        ]
        self.registry = {"v/sparse": {"category": "regular_attention"},
                         "v/linear": {"category": "hybrid_linear"}}

    def test_series_and_unresolved_denominator(self):
        raw = {"text": self.rows}
        broad = analyze(raw, self.registry, [], str(self.end))
        detail = analyze_attention(raw, self.registry, [], str(self.end),
                                   {"v/sparse": {"style": "sparse_attention"}})
        for study, keys, expected in [(broad, HYBRIDS, "25.00%"), (detail, ATTENTION, "45.00%")]:
            with self.subTest(expected=expected):
                svg = thumbnail(study, "Usage", keys, COLORS)
                ElementTree.fromstring(svg)
                self.assertIn("<polyline", svg)
                self.assertIn(expected, svg)
                self.assertIn(expected, snapshot(study, keys, COLORS))
                self.assertIn("—", svg)  # No reported second series.

    def test_incomplete_window_has_no_endpoint_or_growth(self):
        data = analyze({"text": self.rows[4:]}, self.registry, [], str(self.end))
        svg = thumbnail(data, "Usage", HYBRIDS, COLORS)
        self.assertIn("Linear hybrids —", svg)
        self.assertNotIn('cx="550.0"', svg)
        self.assertIn("No comparison available", snapshot(data, HYBRIDS, COLORS))
