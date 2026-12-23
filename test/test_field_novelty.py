"""src/field_novelty.py 的單元測試。

背景:第一版 extract_idea_fields 沒有排除 industry/sector/subindustry/market 這幾個
「分組關鍵字」——它們剛好也是資料庫裡的真實欄位,alphaCount 高達 17萬~41萬(幾乎每個alpha
的 group_rank 都會用到),導致新穎度分數完全被這幾個關鍵字蓋過,量到的是「有沒有用
group_rank」而不是「訊號本身冷不冷門」。這裡把這個回歸測試寫下來,不要再犯第二次。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.field_novelty import UTILITY_FIELDS, extract_idea_fields, get_alpha_count  # noqa: E402


class TestFieldNovelty(unittest.TestCase):
    def test_grouping_keywords_are_excluded(self):
        """今天實測踩過的 bug:industry/sector/subindustry/market 不該被當成「主意欄位」。"""
        expr = "group_rank(ts_rank(popular_signal_a / equity, 126), subindustry)"
        fields = extract_idea_fields(expr)
        self.assertIn("popular_signal_a", fields)
        self.assertNotIn("subindustry", fields)
        for kw in ("industry", "sector", "subindustry", "market"):
            self.assertIn(kw, UTILITY_FIELDS, f"{kw} 應該在排除清單裡")

    def test_utility_denominators_are_excluded(self):
        expr = "rank(popular_signal_a / cap)"
        fields = extract_idea_fields(expr)
        self.assertEqual(fields, ["popular_signal_a"])

    def test_multiple_idea_fields_all_extracted(self):
        expr = (
            "0.7 * group_rank(ts_rank(signal_c / close, 126), industry) "
            "+ 0.3 * group_rank(ts_rank(signal_d / assets, 126), industry)"
        )
        fields = set(extract_idea_fields(expr))
        self.assertEqual(fields, {"signal_c", "signal_d"})

    def test_no_idea_fields_returns_empty_list(self):
        # 只用工具型欄位(不含任何「主意」),應該回傳空list,不是誤判成某個工具欄位
        expr = "rank(close / cap)"
        self.assertEqual(extract_idea_fields(expr), [])

    def test_get_alpha_count_unknown_field_returns_zero(self):
        self.assertEqual(get_alpha_count("this_field_does_not_exist_xyz"), 0)

    def test_known_field_alpha_count_is_positive(self):
        self.assertGreater(get_alpha_count("popular_signal_a"), 0)


if __name__ == "__main__":
    unittest.main()
