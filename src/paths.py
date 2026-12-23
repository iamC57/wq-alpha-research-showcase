"""集中管理專案裡所有路徑常數,不要讓每個模組各自算一次 `Path(__file__).resolve()...`。

架構(仿照 WQ_open_machine_taiwan 的 DB/AlphaDB、DB/ResearchDB 分法):
    wq-alpha-research/
    ├── DB/
    │   ├── session_cache.pkl      登入態快取(全域共用,不分腳本——見下方說明)
    │   ├── AlphaDB/               單支 alpha 任務的執行狀態(pending/complete/error)
    │   └── ResearchDB/
    │       └── results/           GA 搜尋/批次回測跑出來的 CSV、JSON 結果
    ├── references/                本地字段資料庫快取
    ├── src/                       核心程式碼(本檔案所在)
    ├── scripts/                   可執行的入口腳本
    ├── doc/                       文件
    └── test/                      單元測試

2026-08-25加:AlphaDB資料夾可以用環境變數 WQ_ALPHA_DB_SUBDIR 覆蓋(預設還是"AlphaDB")。
起因:一般的 run_ga_search_*.py 每次啟動都會 shutil.rmtree 整個 AlphaDB 重來,如果兩支腳本
共用同一個資料夾、又不小心同時跑,會互相洗掉對方還沒寫進CSV的真實資料(今天已經真的
發生過兩次)。Power Pool每週題目都會換、需要能跟其他研究線同時跑,所以讓它用專屬的
"AlphaDB_power_pool" 子資料夾,徹底不會撞到共用的那份。
session_cache.pkl 特意不跟著隔離——那是登入態,同一個帳號到處都一樣,分開只會讓每支腳本
各自重新登入,更快用完每天的生物辨識驗證次數。
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DB_ROOT = PROJECT_ROOT / "DB"
ALPHA_DB_PATH = DB_ROOT / os.environ.get("WQ_ALPHA_DB_SUBDIR", "AlphaDB")
RESEARCH_DB_PATH = DB_ROOT / "ResearchDB"
RESULTS_DIR = RESEARCH_DB_PATH / "results"
SESSION_CACHE_PATH = DB_ROOT / "session_cache.pkl"

REFERENCES_DIR = PROJECT_ROOT / "references"
FIELD_DATA_PATH = REFERENCES_DIR / "wq_usa_top3000_delay1_data_fields.json"


def ensure_dirs():
    """確保所有需要用到的資料夾都存在,呼叫多次是安全的(exist_ok=True)。"""
    for p in (ALPHA_DB_PATH / "pending", ALPHA_DB_PATH / "complete", ALPHA_DB_PATH / "error", RESULTS_DIR):
        p.mkdir(parents=True, exist_ok=True)
