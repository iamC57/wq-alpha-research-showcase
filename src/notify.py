"""GA search常常要跑很久(10x30 live跑了一個多小時),人不會一直盯著terminal——
跑完或中途出錯時主動推播到Telegram,不用回來才發現昨天那種400錯誤跑到一半就掛了。
"""
import json
import os

import requests

from .paths import PROJECT_ROOT

TELEGRAM_API = "https://api.telegram.org"
# 2026-08-25加:環境變數只在export的那個terminal視窗有效,今天已經因為換視窗漏掉好幾次通知——
# 改成優先讀這個本地檔案(跟credential.txt同樣gitignored),裝一次就不用每個新視窗重新export。
_CREDENTIALS_PATH = PROJECT_ROOT / "telegram_credentials.json"


def _load_credentials():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if token and chat_id:
        return token, chat_id
    if _CREDENTIALS_PATH.exists():
        data = json.loads(_CREDENTIALS_PATH.read_text(encoding="utf-8"))
        return data.get("bot_token"), data.get("chat_id")
    return None, None


def send_telegram(text: str) -> None:
    """讀環境變數或 telegram_credentials.json 送通知。
    兩個管道都沒設定就靜默跳過——通知是附加功能,不該因為沒設定或送失敗而讓GA search本體掛掉。
    """
    token, chat_id = _load_credentials()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"{TELEGRAM_API}/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text},
            timeout=10,
        )
    except Exception:
        pass
