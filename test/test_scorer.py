"""src/scorer.py 的單元測試——只測不需要網路/BRAIN session 的部分
(CombinedPiecewiseScorer 及其依賴的分段線性函式;CorrelationPenaltyScorer/NoveltyPenaltyScorer
需要真實 session 或 alpha id,留給實際跑 GA 時驗證)。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scorer import CombinedPiecewiseScorer, NoveltyPenaltyScorer  # noqa: E402


def make_alpha(sharpe, turnover, fitness=0.0, regular=""):
    alpha = Mock()
    alpha.result = {"is": {"sharpe": sharpe, "turnover": turnover, "fitness": fitness}}
    alpha.payload = {"regular": regular}
    alpha._json = {"result": alpha.result}
    return alpha


class TestCombinedPiecewiseScorer(unittest.TestCase):
    def setUp(self):
        self.scorer = CombinedPiecewiseScorer()

    def test_extreme_sharpe_is_rejected(self):
        """今天SKILL.md提到的教訓:Sharpe>6通常代表lookahead bias/資料錯誤,不該被鼓勵。"""
        alpha = make_alpha(sharpe=8.0, turnover=0.1)
        self.assertEqual(self.scorer.score(alpha), -1000.0)

    def test_extreme_turnover_is_rejected(self):
        alpha = make_alpha(sharpe=1.5, turnover=0.95)
        self.assertEqual(self.scorer.score(alpha), -1000.0)

    def test_high_sharpe_low_turnover_scores_well(self):
        good = make_alpha(sharpe=2.0, turnover=0.1)
        weak = make_alpha(sharpe=0.5, turnover=0.1)
        self.assertGreater(self.scorer.score(good), self.scorer.score(weak))

    def test_high_turnover_penalized_even_with_same_sharpe(self):
        """今天G2 v1的真實案例:Sharpe 2.4但Turnover 75%,連平台硬上限70%都超過——
        純看Sharpe的scorer會選它,CombinedPiecewiseScorer應該要懲罰它。"""
        low_turnover = make_alpha(sharpe=2.4, turnover=0.15)
        high_turnover = make_alpha(sharpe=2.4, turnover=0.75)
        self.assertGreater(self.scorer.score(low_turnover), self.scorer.score(high_turnover))


class TestNoveltyPenaltyScorer(unittest.TestCase):
    def test_common_field_penalized_more_than_rare_field(self):
        base = CombinedPiecewiseScorer()
        scorer = NoveltyPenaltyScorer(base_scorer=base, penalty_weight=3.0)

        common_field_alpha = make_alpha(
            sharpe=1.8, turnover=0.1,
            regular="group_rank(ts_rank(popular_signal_a / equity, 126), subindustry)",  # synthetic alphaCount 60000
        )
        rare_field_alpha = make_alpha(
            sharpe=1.8, turnover=0.1,
            regular="group_rank(ts_rank(rare_signal_b, 126), subindustry)",  # synthetic alphaCount 20000
        )
        self.assertGreater(
            scorer.score(rare_field_alpha), scorer.score(common_field_alpha),
            "同樣的Sharpe/Turnover,用了alphaCount更低(更冷門)欄位的候選分數應該更高",
        )

    def test_pure_utility_fields_no_penalty(self):
        base = CombinedPiecewiseScorer()
        scorer = NoveltyPenaltyScorer(base_scorer=base, penalty_weight=3.0)
        alpha = make_alpha(sharpe=1.8, turnover=0.1, regular="rank(close / cap)")
        self.assertEqual(scorer.score(alpha), base.score(alpha), "沒有主意欄位時不該扣分")


if __name__ == "__main__":
    unittest.main()
