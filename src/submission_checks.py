"""Read-only BRAIN checks. An empty or unfinished response cannot authorize a POST."""
import math
import time

from .worker import BRAIN_API_URL

CORRELATIONS = ("SELF_CORRELATION", "PROD_CORRELATION")


def warning_gap(check):
    """Some simulated WARNINGs on numeric IS gates become FAIL at /check."""
    name = check.get("name", "")
    if not name.startswith("LOW_") and name not in {"IS_LADDER_SHARPE", "HIGH_TURNOVER"}:
        return 0.
    value, limit = check.get("value"), check.get("limit")
    if not all(type(x) in (int, float) and math.isfinite(x) for x in (value, limit)):
        return 0.
    difference = value - limit if name == "HIGH_TURNOVER" else limit - value
    return min(2., max(0., difference) / max(abs(limit), .01))


def run_check(session, alpha_id, max_wait=600):
    url = f"{BRAIN_API_URL}/alphas/{alpha_id}/check"
    waited = 0.
    while True:
        # BrainSession handles 401 and rate limits. A 200 can still be asynchronous.
        resp = session.get(url)
        if resp.status_code != 200:
            raise RuntimeError(f"Check returned HTTP {resp.status_code}")
        retry = float(resp.headers.get("Retry-After", 0))
        if not retry:
            break
        if not math.isfinite(retry) or retry < 0 or waited + retry > max_wait:
            raise TimeoutError("Official check did not finish in time")
        time.sleep(retry)
        waited += retry

    data = resp.json()
    checks = (data.get("is") or {}).get("checks") or []
    if not isinstance(checks, list) or not all(isinstance(c, dict) and c.get("name") for c in checks):
        raise ValueError("Malformed official checks")
    problems = [c for c in checks if c.get("result") not in {"PASS", "WARNING"}
                or (c["name"] in CORRELATIONS and c.get("result") != "PASS")
                or (c.get("result") == "WARNING" and warning_gap(c) > 0)]
    info = {c["name"]: c.get("value") for c in checks if c["name"] in CORRELATIONS}
    for name in CORRELATIONS:
        if name not in info:
            problems.append({"name": name, "result": "MISSING"})
    return checks, problems, info
