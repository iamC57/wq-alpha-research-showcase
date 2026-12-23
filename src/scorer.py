import math
from abc import ABC, abstractmethod
from typing import List

import numpy as np


class ScorerBase(ABC):
    @abstractmethod
    def get_name(self) -> str:
        ...

    @abstractmethod
    def score(self, alpha) -> float:
        ...

    def score_list(self, alpha_list) -> List[float]:
        return [self.score(alpha) for alpha in alpha_list._alphas]


class SharpeScorer(ScorerBase):
    def get_name(self) -> str:
        return "sharpe"

    def score(self, alpha) -> float:
        return alpha.result.get("is", {}).get("sharpe", -100)


class FitnessScorer(ScorerBase):
    def get_name(self) -> str:
        return "fitness"

    def score(self, alpha) -> float:
        return alpha.result.get("is", {}).get("fitness", -100)


# ---- 移植自 WQ_open_machine_taiwan(顧問推薦的新工具) ----
# 動機:純用 SharpeScorer 選種,GA 會演化出「Sharpe很高但換手率爆炸」的基因
# (今天實測過的 G2 v1:Sharpe 2.4、Turnover 75%,連平台硬上限70%都超過),
# 因為 GA 選種階段根本沒看換手率這個維度。這裡加一個同時看 Sharpe 跟 Turnover
# 的分段線性複合分數,讓 GA 天生就會避開高換手陷阱,不用等模擬完才發現 Fitness 不過。
def _piecewise_score(x, low_threshold, high_threshold, low_score, mid_slope, low_slope, high_slope, abs_value=False):
    """三段線性函式:x<=low_threshold 用 low_slope,low_threshold~high_threshold 用 mid_slope,
    x>=high_threshold 用 high_slope。"""
    x = abs(x) if abs_value else x
    high_score = low_score + (high_threshold - low_threshold) * mid_slope
    if x <= low_threshold:
        return low_score + (x - low_threshold) * low_slope
    if x >= high_threshold:
        return high_score + (x - high_threshold) * high_slope
    return low_score + (x - low_threshold) * mid_slope


def _sharpe_piecewise(sharpe: float) -> float:
    # |sharpe|<=1.5 陡降(懲罰太弱的訊號)、1.5~5.0 正常線性給分、>5.0 幾乎不再加分
    # (現實中 Sharpe>5 通常代表有 lookahead bias/資料錯誤,不該無限加分鼓勵)
    return _piecewise_score(
        sharpe, low_threshold=1.5, high_threshold=5.0,
        low_score=0.0, mid_slope=1.0, low_slope=5.0, high_slope=0.05, abs_value=True,
    )


def _turnover_piecewise(turnover: float) -> float:
    # turnover<=0.3 幾乎不扣分、0.3~0.7 中度懲罰、>0.7(平台硬上限)重度懲罰
    return _piecewise_score(
        turnover, low_threshold=0.3, high_threshold=0.7,
        low_score=0.0, mid_slope=-6.0, low_slope=-1.0, high_slope=-50.0, abs_value=False,
    )


class PiecewiseSharpeScorer(ScorerBase):
    def get_name(self) -> str:
        return "piecewise_sharpe"

    def score(self, alpha) -> float:
        sharpe = alpha.result.get("is", {}).get("sharpe", -100)
        if abs(sharpe) > 6:  # 極端值直接重罰,避免GA被明顯異常的模擬結果誤導
            return -1000.0
        return _sharpe_piecewise(sharpe)


class PiecewiseTurnoverScorer(ScorerBase):
    def get_name(self) -> str:
        return "piecewise_turnover"

    def score(self, alpha) -> float:
        turnover = alpha.result.get("is", {}).get("turnover", 1.0)
        if turnover > 0.9:
            return -1000.0
        return _turnover_piecewise(turnover)


class CombinedPiecewiseScorer(ScorerBase):
    """保留給早期 Sharpe 基準實驗使用。提交導向搜尋使用 SubmissionScorer。"""

    def get_name(self) -> str:
        return "combined_piecewise"

    def score(self, alpha) -> float:
        is_ = alpha.result.get("is", {})
        sharpe, turnover = is_.get("sharpe", -100), is_.get("turnover", 1.0)
        if abs(sharpe) > 6 or turnover > 0.9:
            return -1000.0
        return _sharpe_piecewise(sharpe) + _turnover_piecewise(turnover)


# ---- 相關性感知 scorer(2026-08-22 補上) ----
# 動機:H1 跟 D1 相關性 0.82、G2 跟既有 alpha 相關性 0.76,兩個都是「指標過關但 BRAIN 官方
# SELF_CORRELATION 擋下來」才被迫放棄。CombinedPiecewiseScorer 完全看不到這個維度——GA 選種
# 階段可能一直在演化「Sharpe 很高但注定會撞既有 alpha」的基因,白白浪費好幾代的搜尋跟 API 額度。
# 用裝飾器模式包住任何一個 base scorer,額外扣掉「跟既有 ACTIVE alpha 相關性過高」的分數。
class CorrelationPenaltyScorer(ScorerBase):
    """包住 base_scorer,加一項相關性懲罰。第一次呼叫 score() 時才抓一次既有 ACTIVE alpha 的
    日收益,整個 GA run 全程共用快取(不會每個候選都重打一次 API,避免浪費額度、拖慢GA)。

    session 需要是有登入態的 BrainSession(或介面相容的 requests.Session),
    直接傳 Worker.sess 就可以——兩者共用同一份磁碟快取的登入 session,不用重複登入。

    FakeWorker 乾跑時 alpha.result 沒有 "id" 欄位,會直接跳過相關性檢查、只回傳 base 分數,
    不會誤打真實 API。
    """

    def __init__(self, base_scorer: ScorerBase, session, corr_threshold: float = 0.7, penalty_weight: float = 30.0):
        self.base_scorer = base_scorer
        self.session = session
        self.corr_threshold = corr_threshold
        self.penalty_weight = penalty_weight
        self._active_returns_cache = None

    def get_name(self) -> str:
        return f"corr_penalty({self.base_scorer.get_name()})"

    def _active_returns(self):
        if self._active_returns_cache is None:
            from .correlation import daily_returns, fetch_pnl, get_active_alphas

            active = get_active_alphas(self.session)
            cache = {}
            for a in active:
                alpha_id = a.get("id")
                pnl = fetch_pnl(self.session, alpha_id)
                if pnl is not None:
                    cache[alpha_id] = daily_returns(pnl)
            self._active_returns_cache = cache
            print(f"  [相關性快取] 抓到 {len(cache)}/{len(active)} 支既有 ACTIVE alpha 的日收益,本次GA run全程共用")
        return self._active_returns_cache

    def score(self, alpha) -> float:
        base = self.base_scorer.score(alpha)
        alpha_id = alpha.result.get("id")
        if not alpha_id:
            return base  # 乾跑模式或這顆還沒有真正的BRAIN alpha id,無法算相關性

        from .correlation import aligned_correlation, daily_returns, fetch_pnl

        my_pnl = fetch_pnl(self.session, alpha_id)
        if my_pnl is None:
            return base
        my_ret = daily_returns(my_pnl)

        max_corr = 0.0
        for other_id, other_ret in self._active_returns().items():
            corr, overlap = aligned_correlation(my_ret, other_ret)
            if corr is not None:
                max_corr = max(max_corr, abs(corr))

        # 存回 alpha 結果,讓後續(如CSV輸出)不用重打API就能直接看到這顆的相關性風險——
        # 今天靠原始Fitness排序選出來的第一名(RR7k9RPb)實測相關性0.768超標,不能提交,
        # 這種「指標漂亮但相關性超標」的陷阱,寫進CSV才不會每次都要另外驗證才發現。
        alpha._json["result"]["max_corr_vs_active"] = max_corr

        if max_corr < self.corr_threshold:
            return base
        # 呼應今天 H1/G2 的教訓:指標再漂亮,相關性過門檻一樣不能提交,重罰讓GA天生避開這個方向
        penalty = self.penalty_weight * (max_corr - self.corr_threshold + 0.05)
        return base - penalty


class NoveltyPenaltyScorer(ScorerBase):
    """舊版欄位熱門度懲罰。新流程只記錄 alphaCount，另讀官方 PROD 檢查。"""

    def __init__(self, base_scorer: ScorerBase, penalty_weight: float = 3.0):
        self.base_scorer = base_scorer
        self.penalty_weight = penalty_weight

    def get_name(self) -> str:
        return f"novelty_penalty({self.base_scorer.get_name()})"

    def score(self, alpha) -> float:
        base = self.base_scorer.score(alpha)
        expr = alpha.payload.get("regular", "")

        from .field_novelty import extract_idea_fields, get_alpha_count

        idea_fields = extract_idea_fields(expr)
        if not idea_fields:
            return base

        max_count = max(get_alpha_count(f) for f in idea_fields)
        alpha._json["result"]["max_field_alpha_count"] = max_count
        # log10 縮放:alphaCount 從 0 到 40萬+ 橫跨好幾個數量級,線性懲罰會失衡
        penalty = self.penalty_weight * math.log10(max_count + 1)
        return base - penalty


def _finite(value):
    return value if type(value) in (float, int) and np.isfinite(value) else None


def _correlation(metrics, check, field):
    values = [_finite(check.get("value")), _finite(metrics.get(field))]
    return max((abs(v) for v in values if v is not None), default=None)


def metric_gap(fitness, sharpe, turnover, *, min_fitness=1., min_sharpe=1.25,
               min_turnover=.01, max_turnover=.70):
    """Normalized distance to feasibility. No incentive to lower already valid turnover."""
    return (max(0., 1 - fitness / min_fitness) + max(0., 1 - sharpe / min_sharpe)
            + max(0., 1 - turnover / min_turnover) + max(0., turnover / max_turnover - 1))


class SubmissionScorer(ScorerBase):
    """Rank by feasibility first. Only a fresh official check can authorize submission."""

    def __init__(self, session=None, *, corr_threshold=.7, prod_threshold=.7, min_sharpe=1.25, check_top=0):
        from .correlation import ReturnBook

        self.book = ReturnBook(session)
        self.corr_threshold = corr_threshold
        self.prod_threshold = prod_threshold
        self.min_sharpe = min_sharpe
        self.check_top = check_top
        self._official = {}
        # 2026-12-18 Claude：官方檢查判定 PROD_CORRELATION 過高的 ID -> (PROD 值, 門檻)。
        # 同一族的近親（日收益 |r| ≥ sibling_corr）推定也會撞車，搜尋時就扣分，
        # 不必等到整輪結束才在提交時發現（曾經整輪過 IS 的候選全部同一族、全部撞 PROD）。
        self._prod_hot = {}
        self.sibling_corr = .8

    def get_name(self):
        return "submission"

    def score(self, alpha):
        from .simulation_cache import valid_metrics
        from .submission_checks import warning_gap

        r = alpha.result
        if not valid_metrics(r) or abs(r["is"]["sharpe"]) > 6:
            r["screen"] = "invalid"
            return -1000.
        self.book.annotate(r)
        m = r["is"]
        rows = [c for c in m.get("checks") or [] if isinstance(c, dict) and c.get("name")]
        official = self._official.get(r.get("id"))
        if official:
            refreshed = {c["name"] for c in official[0]}
            rows = [c for c in rows if c["name"] not in refreshed] + official[0]
        checks = {c["name"]: c for c in rows}
        failures = {c["name"] for c in rows if c.get("result") == "FAIL"
                    or (c.get("result") == "WARNING" and warning_gap(c) > 0)}

        def limit(name, fallback):
            return _finite(checks.get(name, {}).get("limit")) or fallback

        fit, sh, to = m["fitness"], m["sharpe"], m["turnover"]
        r["sharpe_limit"] = max(self.min_sharpe, limit("LOW_SHARPE", self.min_sharpe))
        gap = metric_gap(fit, sh, to, min_fitness=max(1., limit("LOW_FITNESS", 1.)),
                         min_sharpe=r["sharpe_limit"],
                         min_turnover=max(.01, limit("LOW_TURNOVER", .01)),
                         max_turnover=min(.70, limit("HIGH_TURNOVER", .70)))
        if gap > 0:
            failures.add("METRICS")
        if r.get("status") == "ACTIVE":
            failures.add("ACTIVE")

        self_check = checks.get("SELF_CORRELATION", {})
        prod_check = checks.get("PROD_CORRELATION", {})
        reported = _correlation(m, self_check, "selfCorrelation")
        active = _finite(r.get("max_corr_vs_active"))
        self_corr = max((abs(v) for v in (active, reported) if v is not None), default=None)
        prod = _correlation(m, prod_check, "prodCorrelation")
        r["prod_corr"], r["self_corr"] = prod, self_corr
        self_limit = min(self.corr_threshold, limit("SELF_CORRELATION", self.corr_threshold))
        # An explicit platform PASS takes precedence over an assumed PROD limit.
        prod_limit = limit("PROD_CORRELATION", math.inf if prod_check.get("result") == "PASS"
                           else self.prod_threshold)
        for name, value, cap in (("SELF_CORRELATION", self_corr, self_limit),
                                 ("PROD_CORRELATION", prod, prod_limit)):
            if value is not None and value >= cap:
                failures.add(name)
                gap += .3 + 3 * (value - cap)
        # 推定 PROD：自己沒有官方 PROD 值時，取與已知撞車 ID 的 |r| × 該 ID 的 PROD 值。
        # 只是啟發式，不能授權提交；真正提交前一律重跑 /check。
        r["prod_inferred"] = None
        if prod is None and not official:
            inferred = self._inferred_prod(r.get("id"))
            if inferred is not None:
                est, cap = inferred
                r["prod_inferred"] = round(est, 4)
                if est >= cap:
                    failures.add("PROD_SIBLING")
                    gap += .3 + 3 * (est - cap)

        # Keep a gradient even when every member fails. Extra IS checks (including
        # sub-universe / ladder) cannot be offset by a spectacular margin.
        extra = failures - {"METRICS", "LOW_FITNESS", "LOW_SHARPE", "LOW_TURNOVER",
                            "HIGH_TURNOVER", "SELF_CORRELATION", "PROD_CORRELATION", "PROD_SIBLING"}
        gap += .15 * len(extra)
        # 2026-12-17 Claude:IS_LADDER_SHARPE(最近兩年 Sharpe)單獨給 2.0 的權重。
        # 曾經有一輪全期 Sharpe 過門檻的候選全部只卡這一項,原本 0.2 的權重讓接近門檻和
        # 差很遠的候選只差一點點分數,跟 margin/drawdown 的 tie-breaker 一樣大,
        # GA 看不出該往哪邊演化。其他額外檢查維持 0.2。
        ladder_weight = {"IS_LADDER_SHARPE": 2.}
        gap += sum(ladder_weight.get(name, .2) * warning_gap(checks[name]) for name in extra if name in checks)
        confirmed = bool(official and not official[1])
        r["official_check"] = "unchecked"
        if official:
            if any(issue.get("result") == "FAIL" or warning_gap(issue) > 0 for issue in official[1]):
                r["official_check"] = "fail"
            else:
                r["official_check"] = "pass" if confirmed else "incomplete"
        r["screen"] = "blocked" if failures else ("screened" if confirmed else "review")
        r["blockers"] = sorted(failures)
        margin = _finite(m.get("margin")) or 0.
        drawdown = _finite(m.get("drawdown")) or 0.
        # Bounded tie breakers. 0.001 margin = 10 bps. Never train on hidden OS.
        quality = (.35 * np.tanh(fit - 1) + .15 * np.tanh(sh - self.min_sharpe)
                   + .30 * np.tanh(margin / .001) - .10 * np.tanh(abs(drawdown) / .15)
                   - .10 * max(self_corr or 0., prod or 0.))
        if r.get("active_complete") is False:
            quality -= .25
        if failures:
            return float(-2 - min(900., gap) + .1 * quality)
        return float((4 if confirmed else 1) + quality)

    def check_generation(self, slots, scores):
        """Optional read-only preflight, once per ID per search. Always recheck at submit."""
        if not self.check_top or not self.book.session:
            return
        from .submission_checks import run_check

        ranked = sorted((a for a in slots if a.name in scores and a.result.get("id") not in self._official),
                        key=lambda a: scores[a.name], reverse=True)
        for candidate in self.shortlist(ranked)[:self.check_top]:
            aid = candidate.result["id"]
            try:
                self._official[aid] = run_check(self.book.session, aid)
            except (TimeoutError, ValueError) as exc:
                print(f"[check] {candidate.name} incomplete: {exc}")
                self._official[aid] = ([], [{"name": "CHECK", "result": "INCOMPLETE"}], {})
        for aid, (checks, _problems, info) in self._official.items():
            value = _finite(info.get("PROD_CORRELATION"))
            row = next((c for c in checks if c.get("name") == "PROD_CORRELATION"), {})
            cap = _finite(row.get("limit")) or self.prod_threshold
            if value is not None and (row.get("result") == "FAIL" or value >= cap):
                self._prod_hot[aid] = (value, cap)
        # 重新計分整代：被檢查的 ID 用官方結果，近親用推定 PROD。
        for a in slots:
            if a.name in scores and (a.result.get("id") in self._official or self._prod_hot):
                scores[a.name] = a.result["search_score"] = self.score(a)

    def _inferred_prod(self, aid):
        best = None
        for hot, (value, cap) in self._prod_hot.items():
            corr = self.book.compare(aid, hot) if aid and aid != hot else None
            if corr is not None and corr >= self.sibling_corr:
                est = corr * value
                if best is None or est - cap > best[0] - best[1]:
                    best = (est, cap)
        return best

    def parents(self, ranked, count):
        """Prefer distinct signals within each feasibility tier, then fill from that tier."""
        selected = []
        for status in ("screened", "review", "blocked"):
            group = [a for a in ranked if a.result.get("screen") == status]
            diverse = self.book.independent(group, self.corr_threshold, limit=count)
            selected.extend(diverse)
            selected.extend(a for a in group if a not in diverse)
            if len(selected) >= count:
                break
        return selected[:count]

    def shortlist(self, ranked):
        eligible = [a for a in ranked if a.result.get("screen") in ("review", "screened")
                    and a.result.get("active_complete")
                    and a.result.get("official_check") != "incomplete"]
        return self.book.independent(eligible, self.corr_threshold, strict=True)
