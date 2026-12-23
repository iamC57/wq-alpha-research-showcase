"""單獨完成 BRAIN 登入(含生物驗證),把 session 存成 pickle 快取到
brain_infra/session_cache.pkl,4 小時內執行 run_ga_search*.py --live 都會直接複用,
不用每次都重新掃臉驗證。

用法:
    export WQ_BRAIN_USERNAME=...
    export WQ_BRAIN_PASSWORD=...
    python scripts/brain_login.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.worker import BrainSession  # noqa: E402

if __name__ == "__main__":
    # 2026-12-17 修:以前這裡是 BrainSession(),只要舊的 session_cache.pkl 存在就直接載入、
    # 根本不會重新登入,卻照樣印「已認證」——快取過期好幾個月也一樣。這支腳本的用途就是
    # 「現在重新登入」,所以一定要 force_relogin。
    BrainSession(force_relogin=True)
    print("Session 已認證並快取,4 小時內免重新驗證。")
