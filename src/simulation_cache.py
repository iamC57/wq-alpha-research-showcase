"""Deduplicate the actual BRAIN request, independently of GA names and scoring."""
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from .alpha import Alpha, AlphaStage
from .alpha_list import AlphaList


def payload_key(payload: dict) -> str:
    # Do not rewrite internal whitespace, comments or FASTEXPR identifiers.
    data = dict(payload)
    if isinstance(data.get("regular"), str):
        data["regular"] = data["regular"].strip()
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def valid_metrics(result):
    metrics = result.get("is")
    if not isinstance(metrics, dict) or result.get("error"):
        return False
    if result.get("status") in {"ERROR", "CANCELLED", "FAILED", "FAIL", "PENDING"}:
        return False
    return all(type(metrics.get(k)) in (int, float) and math.isfinite(metrics[k])
               for k in ("fitness", "sharpe", "turnover"))


class SimulationCache:
    """One instance per run. Disk stores only IDs, never scores or ACTIVE snapshots."""

    def __init__(self, path: Path | None = None, *, scope=None, fetch_result=None):
        self.memory = {}
        self.counts = Counter()
        self.path = path
        self.scope = scope
        self.fetch_result = fetch_result
        if path is not None:
            if not scope or not callable(fetch_result):
                raise ValueError("Persistent simulation cache requires an account/epoch and a result reader")
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path, timeout=30)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS simulations (
                    scope TEXT, key TEXT, alpha_id TEXT NOT NULL, PRIMARY KEY(scope, key))""")

    def _disk_hit(self, key):
        if self.path is None:
            return None
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            row = db.execute("SELECT alpha_id FROM simulations WHERE scope=? AND key=?",
                             (self.scope, key)).fetchone()
        if not row:
            return None
        # Refresh checks/status, using the same authenticated session. Transport errors
        # must not silently turn a cache hit into a new, quota-consuming POST.
        result = self.fetch_result(row[0])
        if result.get("id") == row[0] and valid_metrics(result):
            self.memory[key] = deepcopy(result)
            return result
        return None

    def evaluate(self, alphas, on_stall=None):
        """Stage unique misses only. Return independent logical slots, in original order."""
        keys = [payload_key(a.payload) for a in alphas]
        resolved, misses, sources = {}, {}, []
        for key, alpha in zip(keys, alphas):
            if key in resolved or key in misses:
                source = "batch"
            elif key in self.memory:
                source = "memory"
                resolved[key] = (AlphaStage.COMPLETE, self.memory[key])
            elif (hit := self._disk_hit(key)) is not None:
                source = "disk"
                resolved[key] = (AlphaStage.COMPLETE, hit)
            else:
                source = "simulated"
                misses[key] = alpha
            sources.append(source)

        if misses:
            batch = AlphaList(list(misses.values()), [a.name for a in misses.values()])
            batch.sim_and_wait(on_stall=on_stall)
            records = []
            by_file = batch.get_alphas()
            for key, request in misses.items():
                alpha = by_file[request.filename]
                if payload_key(alpha.payload) != key:
                    raise RuntimeError(f"Stale task file for {alpha.name}: payload mismatch")
                resolved[key] = (alpha.stage, alpha.result)
                if alpha.stage != AlphaStage.COMPLETE or not valid_metrics(alpha.result):
                    continue
                aid = alpha.result.get("id")
                if self.path is not None and not aid:
                    continue
                self.memory[key] = deepcopy(alpha.result)
                if self.path is not None:
                    records.append((self.scope, key, aid))
            if records:
                with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                    db.executemany("INSERT OR REPLACE INTO simulations VALUES (?, ?, ?)", records)

        self.counts.update(sources)
        slots = []
        for key, alpha, source in zip(keys, alphas, sources):
            stage, raw = resolved[key]
            result = deepcopy(raw)
            result["cache_source"] = source
            slots.append(Alpha(alpha.name, alpha.payload, stage, result))
        return slots
