"""Field popularity is descriptive. It cannot establish a PROD_CORRELATION verdict."""
import json
import re
from functools import lru_cache
from typing import List

from .paths import FIELD_DATA_PATH, REFERENCES_DIR

# 這些是「工具型」欄位(拿來正規化/當分母/當價量參照用),幾乎每個 alpha 都可能用到,
# alphaCount 天生就會很高(cap alphaCount=433998),不能代表「這個主意跟別人撞了」,要排除。
#
# industry/sector/subindustry/market 這幾個「分組關鍵字」本身也剛好是資料庫裡的真實欄位
# (alphaCount 17萬~41萬,因為幾乎每個alpha的group_rank都會用到它們當分組依據)——
# 一開始漏排除,導致新穎度分數完全被這幾個分組關鍵字蓋過,量到的是「有沒有用group_rank」
# 而不是「訊號本身冷不冷門」,已修正加進來。
UTILITY_FIELDS = {
    "cap", "close", "open", "high", "low", "vwap", "volume", "returns",
    "assets", "sales", "equity", "adv20", "adv60", "adv30",
    "industry", "sector", "subindustry", "market",
}

_field_alpha_counts = None  # 延遲載入的單例快取


def _load_field_alpha_counts():
    global _field_alpha_counts
    if _field_alpha_counts is None:
        data = json.loads(FIELD_DATA_PATH.read_text(encoding="utf-8"))
        _field_alpha_counts = {f["id"]: f.get("alphaCount", 0) for f in data}
    return _field_alpha_counts


def get_alpha_count(field_id: str) -> int:
    return _load_field_alpha_counts().get(field_id, 0)


def extract_idea_fields(expression: str) -> List[str]:
    """從表達式字串裡找出「承載主意」的已知欄位(排除UTILITY_FIELDS)。
    用 token 精確比對(不是子字串搜尋),避免像 close 剛好是別的欄位名稱一部分這種誤判。"""
    field_counts = _load_field_alpha_counts()
    tokens = set(re.split(r"[^A-Za-z0-9_]+", expression))
    return [t for t in tokens if t in field_counts and t not in UTILITY_FIELDS]


@lru_cache(maxsize=16)
def _regional_counts(region, universe, delay):
    prefix = f"wq_{region}_{universe}_delay{delay}".lower()
    counts = {}
    for path in sorted(REFERENCES_DIR.glob(f"{prefix}_*data_fields.json")):
        for field in json.loads(path.read_text(encoding="utf-8")):
            if field.get("alphaCount") is not None:
                counts[field["id"]] = field["alphaCount"]
    return counts


def field_popularity(payload):
    settings = payload["settings"]
    counts = _regional_counts(settings["region"], settings["universe"], settings["delay"])
    tokens = set(re.findall(r"\b[A-Za-z_]\w*", payload["regular"])) - UTILITY_FIELDS
    return max((counts[t] for t in tokens if t in counts), default=None)
