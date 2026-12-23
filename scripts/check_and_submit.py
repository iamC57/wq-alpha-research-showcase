"""把 GA 結果 CSV 裡的候選丟給 BRAIN 官方提交檢查,全過才提交,提交後確認 ACTIVE。

2026-12-17 加。BRAIN 現在有 GET /alphas/{id}/check,會跑完整的提交檢查
(SELF_CORRELATION、PROD_CORRELATION、各種 IS 檢查),以前只能用 alphaCount 猜 PROD_CORRELATION,
現在可以直接拿平台的答案。

流程(一隻一隻來,順序很重要):
  1. 從 CSV 挑 fitness >= --min-fitness 的,依 --sort-by 排序(CHN 比賽看 margin,預設就用 margin)
  2. GET /alphas/{id}/check,等平台算完;有任何一項 FAIL 就跳過
  3. POST /alphas/{id}/submit,再確認 status == ACTIVE
  因為逐隻提交,後面每一隻的 SELF_CORRELATION 會自動把剛交的算進去,不會交出一堆彼此高度相關的。

用法:
    python scripts/check_and_submit.py DB/ResearchDB/results/ga_search_chn_fundamental.csv            # 只檢查
    python scripts/check_and_submit.py DB/ResearchDB/results/ga_search_chn_fundamental.csv --submit   # 檢查+提交
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import RESULTS_DIR, ensure_dirs  # noqa: E402
from src.submission_checks import run_check  # noqa: E402
from src.worker import BRAIN_API_URL, BrainSession  # noqa: E402


def wait_for(session, url, max_wait=600):
    """BRAIN 的 check/submit 都是非同步:回 200 但帶 Retry-After 表示還在算,要一直輪詢到沒有 Retry-After。"""
    waited = 0
    while True:
        resp = session._call("get", url)
        retry = resp.headers.get("Retry-After")
        if resp.status_code == 429:
            retry = retry or "10"
        if not retry or float(retry) == 0:
            return resp
        if waited > max_wait:
            raise TimeoutError(f"{url} 等了 {waited}s 還沒算完")
        time.sleep(float(retry))
        waited += float(retry)


def submit(session, alpha_id):
    resp = session._call("post", f"{BRAIN_API_URL}/alphas/{alpha_id}/submit")
    if resp.status_code not in (200, 201, 202):
        return f"submit_http_{resp.status_code}: {resp.text[:200]}"
    # 提交也是非同步,輪詢到算完
    resp = wait_for(session, f"{BRAIN_API_URL}/alphas/{alpha_id}/submit")
    if resp.status_code == 403:
        return f"rejected: {resp.text[:300]}"
    alpha = session.get(f"{BRAIN_API_URL}/alphas/{alpha_id}").json()
    return alpha.get("status")


def load_candidates(paths, min_fitness, sort_by):
    rows, seen = [], set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                aid = r.get("alpha_id")
                if not aid or aid in seen or r.get("shortlisted") == "False":
                    continue
                try:
                    fit = float(r["fitness"])
                except (KeyError, TypeError, ValueError):
                    continue
                if fit >= min_fitness:
                    seen.add(aid)
                    rows.append(r)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--submit", action="store_true", help="全部檢查都過才真的提交")
    parser.add_argument("--min-fitness", type=float, default=1.0)
    parser.add_argument("--sort-by", choices=["margin", "fitness"], default="margin")
    parser.add_argument("--max-submit", type=int, default=20)
    args = parser.parse_args()

    ensure_dirs()
    session = BrainSession()
    cands = load_candidates(args.csv, args.min_fitness, args.sort_by)
    # 提交前重新確認狀態和 IS 指標，舊 CSV 也能使用。
    enriched = []
    for r in cands:
        a = session.get(f"{BRAIN_API_URL}/alphas/{r['alpha_id']}").json()
        if a.get("status") != "UNSUBMITTED":
            continue
        is_ = a.get("is", {})
        enriched.append((r, a, is_))
    enriched.sort(key=lambda t: t[2].get(args.sort_by) or 0, reverse=True)
    print(f"候選 {len(enriched)} 隻(fitness >= {args.min_fitness}、尚未提交),依 {args.sort_by} 排序")

    log, n_sub = [], 0
    for r, a, is_ in enriched:
        if n_sub >= args.max_submit:
            break
        aid = r["alpha_id"]
        region = a.get("settings", {}).get("region")
        head = (f"{aid} {region} sharpe={is_.get('sharpe')} fitness={is_.get('fitness')} "
                f"turnover={is_.get('turnover')} margin={is_.get('margin')}")
        # 2026-12-18 Claude:平台忙時單隻檢查可能超過 10 分鐘,記下來跳過,不要讓整批中斷
        try:
            checks, fails, info = run_check(session, aid)
        except Exception as exc:  # 逾時或斷線:記下來跳過,其他隻照樣檢查
            print(f"  ? {head}  官方檢查失敗({type(exc).__name__}),跳過")
            log.append({"alpha_id": aid, "region": region, "decision": "check_error", "error": str(exc)[:200]})
            continue
        entry = {"alpha_id": aid, "region": region, "expression": r["expression"], "is": {
            k: is_.get(k) for k in ("sharpe", "fitness", "turnover", "margin", "returns", "drawdown")}, **info}
        if fails:
            print(f"  ✗ {head}  未通過 {[(c['name'], c.get('result'), c.get('value'), c.get('limit')) for c in fails]}")
            entry["decision"] = "failed_check"
            entry["fails"] = [c["name"] for c in fails]
        elif not args.submit:
            print(f"  ✓ {head}  {info}  (未加 --submit)")
            entry["decision"] = "would_submit"
        else:
            status = submit(session, aid)
            print(f"  ★ {head}  {info}  -> {status}")
            entry["decision"] = "submitted" if status == "ACTIVE" else "not_active"
            entry["final_status"] = status
            if status == "ACTIVE":
                n_sub += 1
        log.append(entry)

    out = RESULTS_DIR / f"submit_log_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n成功提交 {n_sub} 隻;紀錄存在 {out}")


if __name__ == "__main__":
    main()
