"""抓這個帳號實際能用的運算子清單,存成本地JSON——2026-08-24連續兩輪live測試踩到
sigmoid/tanh/arc_tan/arc_sin/ts_returns/ts_target_tvr_delta_limit 全部「inaccessible」,
不能再靠猜的去試,直接抓平台自己回報的清單當唯一依據。

用法:
    export WQ_BRAIN_USERNAME=...
    export WQ_BRAIN_PASSWORD=...
    python scripts/fetch_operators.py
"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.worker import BRAIN_API_URL, BrainSession  # noqa: E402

REFERENCES_DIR = REPO_ROOT / "references"


def main():
    session = BrainSession()
    resp = session.get(f"{BRAIN_API_URL}/operators")
    operators = resp.json()

    out_path = REFERENCES_DIR / "wq_operators.json"
    out_path.write_text(json.dumps(operators, indent=2, ensure_ascii=False), encoding="utf-8")

    names = sorted(o.get("name", "") for o in operators) if isinstance(operators, list) else []
    print(f"共 {len(names)} 個運算子,已寫入 {out_path}")
    for suspect in ["sigmoid", "tanh", "arc_tan", "arc_sin", "ts_returns", "ts_target_tvr_delta_limit",
                     "winsorize", "group_cartesian_product", "s_log_1p", "quantile"]:
        print(f"  {suspect}: {'可用' if suspect in names else '不在清單裡'}")


if __name__ == "__main__":
    main()
