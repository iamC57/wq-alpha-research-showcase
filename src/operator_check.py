"""啟動前檢查:TEMPLATE / SPACE 裡用到的運算子是不是都在帳號可用清單裡。

為什麼需要:multi-simulation 一批 10 隻裡只要有一隻用到帳號沒開放的運算子,
整批都會被 CANCELLED。8 月已經因此浪費過好幾批回測額度,12 月又發現
consultant_ideas 的 SPACE 裡還留著 sigmoid/tanh 等不能用的運算子。
與其每次靠記憶,不如在送出任何回測之前就擋下來。

清單來源:scripts/fetch_operators.py 寫出的 references/wq_operators.json。
"""
import json
import re

from src.paths import PROJECT_ROOT

OPERATORS_PATH = PROJECT_ROOT / "references" / "wq_operators.json"
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def used_operators(template: str, space: dict) -> set:
    """找出 TEMPLATE 和 SPACE 所有候選值裡出現的「名字(」——也就是函式呼叫。"""
    texts = [template]
    for values in space.values():
        texts.extend(str(v) for v in values)
    # SPACE 裡像 <limit_op> 這種「值本身就是運算子名稱」的情況,TEMPLATE 寫成 <limit_op>(...),
    # 代入前抓不到,所以也把 TEMPLATE 裡「<placeholder>(」對應的候選值當成運算子。
    names = set()
    for text in texts:
        names.update(_CALL_RE.findall(text))
    for placeholder, values in space.items():
        if re.search(re.escape(placeholder) + r"\s*\(", template):
            names.update(str(v).strip() for v in values if str(v).strip())
    return names


def check_operators(template: str, space: dict, *, max_operators=None) -> None:
    allowed = {op["name"] for op in json.loads(OPERATORS_PATH.read_text(encoding="utf-8"))}
    bad = sorted(used_operators(template, space) - allowed)
    if bad:
        raise ValueError(
            f"這些運算子不在帳號可用清單({OPERATORS_PATH.name})裡,送出會讓整批回測被取消:{bad}。"
            "先跑 scripts/fetch_operators.py 更新清單,或把它們從 TEMPLATE/SPACE 拿掉。"
        )

    if max_operators is not None:
        # Current Power Pool grammar has calls, optional function names and group
        # expressions. Count repeated uses and arithmetic, not just distinct names.
        def count(text):
            return len(_CALL_RE.findall(text)) + len(re.findall(r"[+*/^-]", text))

        upper = count(template)
        for key, values in space.items():
            uses = template.count(key)
            calls = len(re.findall(re.escape(key) + r"\s*\(", template))
            upper += max(uses * count(str(v)) + calls * int(bool(str(v).strip())) for v in values)
        if upper > max_operators:
            raise ValueError(f"Operator count upper bound {upper} exceeds {max_operators}")
