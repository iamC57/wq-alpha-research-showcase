"""src/correlation.py 的單元測試。

背景:舊版(在 scripts/run_candidates.py 裡)要求兩條 PnL 序列長度完全相等才比對,
兩次分開模擬的回測結束日期只要差一天就會靜默跳過、不出警告——這正是 H1/G2 明明
「腳本顯示通過」卻被 BRAIN 官方 SELF_CORRELATION 擋下來的根因之一。這裡把「按日期
交集對齊、不要求長度相等」這個修復寫成回歸測試。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.correlation import aligned_correlation, daily_returns  # noqa: E402


class TestDailyReturns(unittest.TestCase):
    def test_daily_returns_basic(self):
        series = [("2026-01-01", 100.0), ("2026-01-02", 105.0), ("2026-01-03", 103.0)]
        result = daily_returns(series)
        self.assertEqual(result, [("2026-01-02", 5.0), ("2026-01-03", -2.0)])


class TestAlignedCorrelation(unittest.TestCase):
    def test_perfectly_correlated_series(self):
        ret_a = [(f"d{i}", float(i)) for i in range(30)]
        ret_b = [(f"d{i}", float(i) * 2) for i in range(30)]  # 完全線性相關
        corr, overlap = aligned_correlation(ret_a, ret_b)
        self.assertAlmostEqual(corr, 1.0, places=6)
        self.assertEqual(overlap, 30)

    def test_different_length_series_still_align_on_overlap(self):
        """今天修的bug:兩條序列長度不同(回測結束日期差幾天),只要日期有重疊,
        還是要能正確算出相關性,不能因為 len(a) != len(b) 就直接放棄比對。"""
        ret_a = [(f"d{i}", float(i)) for i in range(50)]  # d0..d49
        ret_b = [(f"d{i}", float(i) * 2) for i in range(10, 70)]  # d10..d69,長度也不同
        corr, overlap = aligned_correlation(ret_a, ret_b)
        self.assertIsNotNone(corr, "長度不同但日期有重疊,不該回傳 None")
        self.assertAlmostEqual(corr, 1.0, places=6)
        self.assertEqual(overlap, 40)  # d10..d49 重疊 40 天

    def test_insufficient_overlap_returns_none(self):
        ret_a = [(f"d{i}", float(i)) for i in range(5)]
        ret_b = [(f"e{i}", float(i)) for i in range(5)]  # 完全不同的日期,零重疊
        corr, overlap = aligned_correlation(ret_a, ret_b, min_overlap=20)
        self.assertIsNone(corr)
        self.assertEqual(overlap, 0)

    def test_uncorrelated_series(self):
        ret_a = [(f"d{i}", 1.0 if i % 2 == 0 else -1.0) for i in range(40)]
        ret_b = [(f"d{i}", 1.0 if i % 3 == 0 else -1.0) for i in range(40)]
        corr, overlap = aligned_correlation(ret_a, ret_b)
        self.assertIsNotNone(corr)
        self.assertLess(abs(corr), 0.7, "這兩條序列不該被誤判成高相關")


if __name__ == "__main__":
    unittest.main()
