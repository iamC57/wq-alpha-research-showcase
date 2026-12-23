"""抓某個 region/universe/delay 組合下,BRAIN 所有 data-fields 的完整清單,
存成跟 references/wq_usa_top3000_delay1_data_fields.json 一樣格式的本地快取,
供 run_ga_search_paper4.py 之類的 script 離線查詢欄位、不用每次都打 API。

用法:
    export WQ_BRAIN_USERNAME=...
    export WQ_BRAIN_PASSWORD=...
    python scripts/fetch_data_fields.py --region GLB --universe TOPDIV3000 --delay 1
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.worker import BRAIN_API_URL, BrainSession  # noqa: E402

REFERENCES_DIR = REPO_ROOT / "references"


def fetch_all_fields(session, instrument_type, region, universe, delay, limit=50, category=None, dataset=None):
    fields = []
    offset = 0
    params = {
        "instrumentType": instrument_type,
        "region": region,
        "universe": universe,
        "delay": delay,
        "limit": limit,
    }
    if category:
        params["category"] = category
    if dataset:
        params["dataset.id"] = dataset
    while True:
        try:
            resp = session.get(f"{BRAIN_API_URL}/data-fields", params={**params, "offset": offset})
        except Exception as e:
            # BRAIN's offset-based pagination has a hard cap (deep-pagination limit, typically
            # around offset=10000) and returns 400 past it. Stop here and keep what we already
            # have instead of losing the whole fetch to one page past the wall.
            print(f"    [停在 offset={offset}] {e}")
            break
        data = resp.json()
        batch = data.get("results", data.get("data", []))
        if not batch:
            break
        fields.extend(batch)
        print(f"    offset={offset} 累計 {len(fields)} 筆")
        if len(batch) < limit:
            break
        offset += limit
    return fields


def build_summary(fields, query, limit):
    category_counts = Counter(f.get("category", {}).get("id") for f in fields)
    dataset_counts = Counter(f.get("dataset", {}).get("id") for f in fields)
    type_counts = Counter(f.get("type") for f in fields)
    return {
        "category_counts": dict(category_counts),
        "dataset_counts_top50": dict(dataset_counts.most_common(50)),
        "field_count": len(fields),
        "pages": (len(fields) + limit - 1) // limit if limit else None,
        "query": query,
        "requested_limit": limit,
        "sample_ids": sorted(f["id"] for f in fields)[:20],
        "total_hint": len(fields),
        "type_counts": dict(type_counts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instrument-type", default="EQUITY")
    parser.add_argument("--region", default="GLB")
    parser.add_argument("--universe", default="TOPDIV3000")
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--category", default=None, help="只抓某個類別(如 fundamental),避開全量抓取撞到分頁上限")
    parser.add_argument("--dataset", default=None, help="只抓某個dataset(如 model219),比category更精準")
    args = parser.parse_args()

    session = BrainSession()

    print(f"抓取 {args.instrument_type}/{args.region}/{args.universe}/delay{args.delay}"
          f"{' category=' + args.category if args.category else ''}"
          f"{' dataset=' + args.dataset if args.dataset else ''} 的 data-fields...")
    fields = []
    try:
        fields = fetch_all_fields(
            session, args.instrument_type, args.region, args.universe, args.delay, args.limit,
            args.category, args.dataset
        )
    finally:
        # 就算中途出錯(例如撞到分頁上限而不是優雅停止),已經抓到的部分還是要存下來,
        # 不要讓整次抓取因為最後一頁失敗就前功盡棄。
        print(f"共 {len(fields)} 個欄位")
        query = {
            "instrumentType": args.instrument_type,
            "region": args.region,
            "universe": args.universe,
            "delay": args.delay,
            "category": args.category,
        }
        summary = build_summary(fields, query, args.limit)

        slug = f"wq_{args.region.lower()}_{args.universe.lower()}_delay{args.delay}"
        if args.category:
            slug += f"_{args.category}"
        if args.dataset:
            slug += f"_{args.dataset}"
        slug += "_data_fields"
        fields_path = REFERENCES_DIR / f"{slug}.json"
        summary_path = REFERENCES_DIR / f"{slug}_summary.json"

        fields_path.write_text(json.dumps(fields, indent=2, ensure_ascii=False), encoding="utf-8")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"已寫入 {fields_path}")
        print(f"已寫入 {summary_path}")


if __name__ == "__main__":
    main()
