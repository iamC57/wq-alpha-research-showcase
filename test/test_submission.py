import unittest
from unittest.mock import Mock, patch

from src.alpha import Alpha, AlphaStage
from src.correlation import ReturnBook, aligned_correlation
from src.scorer import SubmissionScorer
from src.submission_checks import run_check


def candidate(aid="a", **metrics):
    values = dict(fitness=1.1, sharpe=1.5, turnover=.1, margin=.001)
    return Alpha(aid, {}, AlphaStage.COMPLETE, {"id": aid, "is": values | metrics})


def check(name, verdict="PASS", **fields):
    return {"name": name, "result": verdict, **fields}


def response(checks, retry=0):
    resp = Mock(status_code=200, headers={"Retry-After": str(retry)})
    resp.json.return_value = {"is": {"checks": checks}}
    return resp


class TestSubmissionScorer(unittest.TestCase):
    def setUp(self):
        self.scorer = SubmissionScorer()

    def test_global_gates_dominate_any_margin(self):
        barely = candidate(fitness=1, sharpe=1.25, turnover=.01, margin=-.1)
        baseline = self.scorer.score(barely)
        self.assertEqual(barely.result["screen"], "review")
        self.assertIsNone(barely.result["prod_corr"])
        for change in (dict(sharpe=-3), dict(fitness=.999), dict(turnover=.0099),
                       dict(turnover=.7001), dict(prodCorrelation=.7), dict(selfCorrelation=-.7),
                       dict(checks=[check("IS_LADDER_SHARPE", "FAIL")]),
                       dict(checks=[check("PROD_CORRELATION", "FAIL")]),
                       dict(checks=[check("LOW_SHARPE", limit=2.0)])):
            a = candidate(margin=100, **change)
            self.assertLess(self.scorer.score(a), baseline)
            self.assertEqual(a.result["screen"], "blocked")

    def test_no_reward_below_floor_and_no_use_of_os(self):
        a = candidate(turnover=.125)
        a.result["os"] = {"sharpe": -9}
        self.assertEqual(self.scorer.score(a), self.scorer.score(candidate(turnover=.01)))
        self.assertGreater(self.scorer.score(candidate(margin=.002)), self.scorer.score(a))
        self.assertGreater(self.scorer.score(candidate(fitness=.91)), self.scorer.score(candidate(fitness=.3)))
        b = candidate(turnover=.70)
        self.scorer.score(b)
        self.assertEqual(b.result["screen"], "review")

    def test_ladder_gap_dominates_tie_breakers(self):
        # 2026-12-17:CHN 只卡最近兩年 Sharpe 時,離門檻近的要明顯勝過 margin/fitness 較好但離門檻遠的
        def ladder(value, **m):
            return candidate(sharpe=2.2, **m, checks=[
                check("LOW_SHARPE", "PASS", value=2.2, limit=2.0),
                check("IS_LADDER_SHARPE", "FAIL", value=value, limit=2.0)])
        near = self.scorer.score(ladder(1.97, fitness=1.2, margin=.001))
        far = self.scorer.score(ladder(1.35, fitness=2.5, margin=.004))
        self.assertGreater(near - far, .3)

    def test_numeric_warnings_are_distinct_from_informational_warnings(self):
        a = candidate(sharpe=1.48, checks=[
            check("LOW_SHARPE", "WARNING", value=1.48, limit=2.0),
            check("LOW_RETURNS", "WARNING", value=.0732, limit=.08),
            check("IS_LADDER_SHARPE", "WARNING", value=.5, limit=2.0),
            check("MATCHES_THEMES", "WARNING")])
        self.scorer.score(a)
        self.assertEqual(set(a.result["blockers"]), {"METRICS", "LOW_SHARPE", "LOW_RETURNS", "IS_LADDER_SHARPE"})
        self.assertEqual(a.result["sharpe_limit"], 2.0)
        session = Mock()
        session.get.return_value = response([check("SELF_CORRELATION"), check("PROD_CORRELATION"),
                                             *a.result["is"]["checks"]])
        self.assertEqual(len(run_check(session, "a")[1]), 3)

    def test_official_limits_and_unknowns(self):
        a = candidate(checks=[check("PROD_CORRELATION", value=.75, limit=.8)])
        self.scorer.score(a)
        self.assertEqual(a.result["prod_corr"], .75)
        self.assertEqual(a.result["screen"], "review")
        a.result["max_corr_vs_active"] = -.71
        self.scorer.score(a)
        self.assertIn("SELF_CORRELATION", a.result["blockers"])
        for value in (None, float("nan"), float("inf")):
            self.assertEqual(self.scorer.score(candidate(sharpe=value)), -1000.)

    def test_greedy_parent_selection_and_shortlist_across_dates(self):
        a, b, c, d = [candidate(x) for x in "abcd"]
        book = self.scorer.book
        book.series = {
            "a": [(i, i) for i in range(40)],
            "b": [(i, -i) for i in range(5, 65)],
            "c": [(i, i % 2) for i in range(3, 60)],
            "d": [(i, i % 3) for i in range(32, 80)],
        }
        for alpha in (a, b, c, d):
            self.scorer.score(alpha)
            alpha.result["active_complete"] = True
        self.assertEqual(self.scorer.parents([a, b, c], 2), [a, c])
        self.assertEqual(self.scorer.shortlist([a, b, c, d]), [a, c])
        c.result["active_complete"] = False
        self.assertEqual(self.scorer.shortlist([a, b, c, d]), [a])

    def test_missing_active_pnl_is_not_zero(self):
        book = ReturnBook(Mock())
        a = candidate()
        with patch("src.correlation.get_active_alphas", return_value=[{"id": "active"}]), \
             patch("src.correlation.fetch_pnl", side_effect=[None, [(i, i**2) for i in range(30)]]) as fetch:
            book.annotate(a.result)
            book.annotate(a.result)
            self.assertEqual(fetch.call_count, 2)
        self.assertIsNone(a.result["max_corr_vs_active"])
        self.assertFalse(a.result["active_complete"])

    def test_constant_and_nonfinite_returns_are_unknown(self):
        base = [(i, i) for i in range(30)]
        for val in (0., float("nan"), float("inf")):
            self.assertEqual(aligned_correlation(base, [(i, val) for i in range(30)]), (None, 30))

    def test_capped_check_reorders_and_is_reused_for_elites(self):
        session = Mock()
        scorer = SubmissionScorer(session, check_top=1)
        scorer.book.active = set()
        scorer.book.series = {"a": [(i, i) for i in range(40)], "b": [(i, i % 2) for i in range(40)]}
        a, b = candidate("a", fitness=1.2), candidate("b")
        slots = [a, b]
        scores = {x.name: scorer.score(x) for x in slots}
        session.get.return_value = response([check("SELF_CORRELATION"), check("PROD_CORRELATION", "FAIL", value=.83)])
        scorer.check_generation(slots, scores)
        self.assertLess(scores["a"], scores["b"])
        self.assertEqual(a.result["prod_corr"], .83)
        self.assertEqual(a.result["official_check"], "fail")
        self.assertEqual(scorer.score(candidate("a", fitness=1.2)), scores["a"])
        session.get.assert_called_once()
        session.post.assert_not_called()
        session.get.return_value = response([check("SELF_CORRELATION"), check("PROD_CORRELATION")])
        scorer.check_generation(slots, scores)
        self.assertEqual(b.result["screen"], "screened")
        self.assertEqual(scorer.shortlist([a, b]), [b])

    def test_prod_failure_propagates_to_correlated_siblings(self):
        # 2026-12-18：官方 PROD 0.83 撞車的 ID，其日收益 |r|≥0.8 的近親在同一代就被扣分
        session = Mock()
        scorer = SubmissionScorer(session, check_top=1)
        scorer.book.active = set()
        base = [(i, (i * 7) % 11 - 5.) for i in range(60)]
        scorer.book.series = {
            "a": base,
            "sib": [(d, v + (.3 if d % 4 else -.3)) for d, v in base],   # |r| 約 0.99
            "far": [(i, (i * 3) % 7 - 3.) for i in range(60)],            # 與 a 幾乎無關
        }
        a, sib, far = candidate("a", fitness=1.3), candidate("sib", fitness=1.25), candidate("far")
        slots = [a, sib, far]
        scores = {x.name: scorer.score(x) for x in slots}
        self.assertEqual(sib.result["screen"], "review")
        session.get.return_value = response([check("SELF_CORRELATION"), check("PROD_CORRELATION", "FAIL", value=.83, limit=.7)])
        scorer.check_generation(slots, scores)
        session.get.assert_called_once()
        self.assertEqual(sib.result["screen"], "blocked")
        self.assertIn("PROD_SIBLING", sib.result["blockers"])
        self.assertGreater(sib.result["prod_inferred"], .7)
        self.assertEqual(far.result["screen"], "review")
        self.assertIsNone(far.result["prod_inferred"])
        self.assertGreater(scores["far"], scores["sib"])
        self.assertEqual(scorer.shortlist([a, sib, far]), [far])  # 撞車的 a 和近親 sib 都不進初選
        # 下一代的新近親在第一次計分時就被擋
        scorer.book.series["sib2"] = scorer.book.series["sib"]
        late = candidate("sib2", fitness=2.)
        scorer.score(late)
        self.assertEqual(late.result["screen"], "blocked")
        # 近親本身拿到官方 PASS 時，以官方結果為準
        scorer._official["sib"] = ([check("PROD_CORRELATION", value=.5)], [], {"PROD_CORRELATION": .5})
        scorer.score(sib)
        self.assertNotIn("PROD_SIBLING", sib.result["blockers"])

    def test_timed_out_optional_check_is_not_shortlisted(self):
        session = Mock()
        session.get.return_value = response([], 601)
        scorer = SubmissionScorer(session, check_top=1)
        scorer.book.active = set()
        scorer.book.series["a"] = [(i, i) for i in range(30)]
        a = candidate()
        scores = {"a": scorer.score(a)}
        scorer.check_generation([a], scores)
        self.assertEqual(a.result["official_check"], "incomplete")
        self.assertFalse(scorer.shortlist([a]))

    def test_incomplete_checks_do_not_authorize_submission(self):
        session = Mock()
        for checks in ([], [check("SELF_CORRELATION")],
                       [check("SELF_CORRELATION"), check("PROD_CORRELATION", "PENDING")],
                       [check("SELF_CORRELATION"), check("PROD_CORRELATION"), check("LOW_RETURNS", "FAIL")]):
            session.get.return_value = response(checks)
            self.assertTrue(run_check(session, "a")[1])
        session.get.return_value = Mock(status_code=403)
        with self.assertRaises(RuntimeError):
            run_check(session, "a")
        session.post.assert_not_called()

    @patch("src.submission_checks.time.sleep")
    def test_asynchronous_read_only_check(self, sleep):
        session = Mock()
        checks = [check("SELF_CORRELATION", value=.55), check("PROD_CORRELATION", value=.33)]
        session.get.side_effect = [response([], 2), response(checks)]
        self.assertEqual(run_check(session, "a"), (checks, [], {"SELF_CORRELATION": .55, "PROD_CORRELATION": .33}))
        sleep.assert_called_once_with(2.)
        session.post.assert_not_called()
