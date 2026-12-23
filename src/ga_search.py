"""Shared CLI for the submission-oriented research drivers."""
import argparse
import csv
import os
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from .alpha import DB_PATH, init_db
from .field_novelty import field_popularity
from .notify import send_telegram
from .operator_check import check_operators
from .paths import RESEARCH_DB_PATH, RESULTS_DIR
from .research_process import GeneticAlgorithmProcess
from .scorer import SubmissionScorer
from .simulation_cache import SimulationCache
from .surrogate import template_id, train
from .worker import BRAIN_API_URL, FakeWorker, Worker, run_worker_in_background


COLUMNS = (
    "name", "alpha_id", "idea", "expression", "decay", "truncation", "sharpe", "fitness",
    "turnover", "max_corr_vs_active", "max_field_alpha_count", "margin", "drawdown", "returns",
    "region", "universe", "delay", "neutralization", "template_id", "cache_source", "search_score",
    "screen", "official_check", "sharpe_limit", "blockers", "self_corr", "prod_corr", "prod_inferred", "active_complete", "shortlisted",
)


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, path)


def export_results(process, out, label):
    """One training row per payload. The separate shortlist still needs /check."""
    ranked = sorted(process.completed.values(), key=lambda a: a.result["search_score"], reverse=True)
    chosen = set(process.scorer.shortlist(ranked))
    fingerprint = template_id(process)
    columns = [*COLUMNS, *(p.strip("<>") for p in process.alpha_space if p.strip("<>") not in COLUMNS)]
    rows = []
    for a in ranked:
        result = a.result
        gene = process.gene_for(a.name)
        expr = a.payload["regular"].strip()
        row = {k.strip("<>"): v for k, v in gene.items()}
        row.update({k: a.payload["settings"].get(k) for k in
                    ("region", "universe", "delay", "neutralization", "decay", "truncation")})
        row.update({k: (result.get("is") or {}).get(k) for k in
                    ("sharpe", "fitness", "turnover", "margin", "drawdown", "returns")})
        row.update({k: result.get(k) for k in
                    ("max_corr_vs_active", "cache_source", "search_score", "screen",
                     "self_corr", "prod_corr", "prod_inferred", "active_complete", "official_check", "sharpe_limit")})
        row.update(name=a.name, alpha_id=result.get("id"), idea=label(expr, gene), expression=expr,
                   max_field_alpha_count=field_popularity(a.payload), template_id=fingerprint,
                   blockers="|".join(result.get("blockers", [])), shortlisted=a in chosen)
        rows.append(row)
    write_csv(out, columns, rows)
    shortlist = out.with_name(f"{out.stem}.shortlist.csv")
    write_csv(shortlist, columns, (row for row in rows if row["shortlisted"]))
    return rows


def run_search(name, template, space, settings, label, *, filename=None, power_pool=False, configure=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="連線回測。預設乾跑，不登入或發通知")
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--population", type=int, default=50)
    parser.add_argument("--select-rate", type=float, default=.5)
    parser.add_argument("--mutation-prob", type=float, default=.05)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--exploration", type=float, default=.2, help="保留給全隨機新個體的比例")
    parser.add_argument("--patience", type=int, default=0, help="最佳分數連續幾代未改善就停止，0 表示關閉")
    parser.add_argument("--corr-threshold", type=float, default=.5 if power_pool else .7)
    parser.add_argument("--prod-threshold", type=float, default=.7, help="平台未提供 PROD limit 時的研究門檻")
    parser.add_argument("--check-top", type=int, default=0, help="每代最多對幾個初選 ID 做官方檢查，預設關閉")
    parser.add_argument("--history", type=Path, nargs="+", help="按時間從舊到新提供歷史 CSV，啟用模型驗證")
    parser.add_argument("--audit-history", action="store_true", help="只離線驗證 --history，不啟動搜尋")
    parser.add_argument("--pool-factor", type=int, default=5)
    parser.add_argument("--cache-epoch", default=date.today().isoformat(), help="回測資料版本，預設本機日期")
    parser.add_argument("--no-disk-cache", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 0 < args.corr_threshold <= 1 or not 0 < args.prod_threshold <= 1:
        parser.error("Correlation thresholds must be in (0, 1]")
    if args.check_top < 0:
        parser.error("--check-top must be non-negative")
    if args.audit_history and not args.history:
        parser.error("--audit-history requires --history")
    suffix = ".csv" if args.live else ".dry.csv"
    out = args.out or RESULTS_DIR / f"ga_search_{filename or name}{suffix}"
    if args.history and not args.audit_history:
        outputs = {out.resolve(), out.with_name(f"{out.stem}.shortlist.csv").resolve()}
        if any(path.resolve() in outputs for path in args.history):
            parser.error("Use --out to keep the new results separate from --history")
    check_operators(template, space, max_operators=8 if power_pool else None)
    scorer = SubmissionScorer(corr_threshold=args.corr_threshold, prod_threshold=args.prod_threshold,
                              min_sharpe=1. if power_pool else 1.25, check_top=args.check_top)
    process = GeneticAlgorithmProcess(
        name, scorer, template, space, settings,
        ga_config={"generation": args.generations, "population": args.population,
                   "select_rate": args.select_rate, "mutation_prob": args.mutation_prob,
                   "elite_count": args.elite_count, "exploration": args.exploration,
                   "pool_factor": args.pool_factor, "patience": args.patience},
    )
    if configure is not None:
        configure(process, out, args)
        scorer = process.scorer
    if args.history:
        process.surrogate = train(process, args.history)
        print(f"[surrogate] enabled={process.surrogate is not None}")
    if args.audit_history:
        return

    # Never wipe a pending queue. Drivers choose a fresh task directory per run.
    if any(Path(DB_PATH).glob("*/*.json")):
        raise RuntimeError(f"Task directory is not empty: {DB_PATH}")
    init_db()
    worker = Worker() if args.live else FakeWorker()
    if args.live:
        scorer.book.session = worker.sess
        if not args.no_disk_cache and worker.sess.cache_account:
            process.cache = SimulationCache(
                RESEARCH_DB_PATH / "simulations.sqlite3",
                scope=f"{worker.sess.cache_account}:{args.cache_epoch}",
                fetch_result=lambda aid: worker.sess.get(f"{BRAIN_API_URL}/alphas/{aid}").json(),
            )
    print(f"[worker] {type(worker).__name__}, disk_cache={process.cache.path is not None}")
    rows = []

    def checkpoint(gen):
        nonlocal rows
        rows = export_results(process, out, label)
        print(f"[{gen}] {len(rows)} unique results, {sum(r['shortlisted'] for r in rows)} "
              f"shortlisted, {dict(process.cache.counts)}")

    def notify(message):
        if args.live:
            send_telegram(f"{name} GA {message}")

    process.on_generation = checkpoint
    process.on_stall = lambda sec: notify(f"{sec / 60:.0f} 分鐘沒有進度")
    run_worker_in_background(worker, on_crash=lambda exc: notify(f"worker 中斷 {exc}"))
    try:
        process.run()
    except Exception as exc:
        notify(f"中斷 {exc}")
        raise
    top = rows[:max(1, len(rows) // 5)]
    mix = Counter(r["idea"] for r in top)
    summary = f"完成 {len(rows)} 筆，待官方檢查 {sum(r['shortlisted'] for r in rows)} 筆，前段分布 {dict(mix)}"
    print(f"{summary}\n{out}")
    notify(summary)
