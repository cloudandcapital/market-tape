import unittest
from unittest.mock import patch

from scripts import build_data


class LeaderboardNameTests(unittest.TestCase):
    @patch.object(build_data.yf, "Ticker")
    def test_provider_names_take_priority_over_fallbacks(self, ticker):
        ticker.return_value.get_info.side_effect = [
            {"longName": "New Company Name", "shortName": "Short Name"},
            {"longName": " msft ", "shortName": "Microsoft"},
            {"longName": "  ", "shortName": "Oracle"},
        ]
        rows = [build_data.empty_row(t, t) for t in ("MKTX", "MSFT", "ORCL")]
        build_data.enrich_leaderboard(rows)
        self.assertEqual([r["name"] for r in rows], ["New Company Name", "Microsoft", "Oracle"])

    @patch.object(build_data.yf, "Ticker")
    def test_provider_outage_preserves_names_rank_order_and_scores(self, ticker):
        ticker.return_value.get_info.side_effect = RuntimeError("provider unavailable")
        rows = [build_data.empty_row(t, t) for t in ("MSFT", "DIS", "UNKNOWN")]
        for row, score in zip(rows, [8.4, 2.1, -5.2]):
            row.update(rs1m=score, last=100.25)
        before = build_data.leaderboard_meta_rows(rows)
        build_data.enrich_leaderboard(rows)
        after = build_data.leaderboard_meta_rows(rows)
        self.assertEqual([r["name"] for r in after], ["Microsoft Corporation", "The Walt Disney Company", "UNKNOWN"])
        self.assertEqual([r["short_name"] for r in after], [r["name"] for r in after])
        for old, new in zip(before, after, strict=True):
            self.assertEqual(new, {**old, "name": new["name"], "short_name": new["short_name"]})
