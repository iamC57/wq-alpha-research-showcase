"""Optional, template-local proposal ranking. No training on final OS or simulator IDs."""
import csv
import math
from dataclasses import dataclass

import numpy as np

from .scorer import metric_gap
from .simulation_cache import payload_key


def template_id(process):
    return payload_key({"regular": process.template, "settings": process.alpha_settings,
                        "genes": sorted(process.alpha_space)})


def features(gene):
    row = {}
    for placeholder, value in gene.items():
        field = placeholder.strip("<>")
        numeric = field.startswith(("window", "days", "backfill_days", "ts_decay_days", "ts_neut_days"))
        if numeric or field.endswith("_window") or field in {"w", "decay", "truncation", "anchor_weight", "weight", "target_tvr"}:
            row[field] = float(value)
        else:
            # e.g. the denominator "1" is a category alongside "cap" and "assets".
            row[field] = str(value)
    return row


@dataclass
class Example:
    block: tuple
    key: str
    gene: dict
    utility: float


def load_examples(process, paths):
    """Paths in chronological order. CSV row order is often sorted by fitness."""
    examples = []
    fingerprint = template_id(process)
    for index, path in enumerate(paths):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if not row.get("alpha_id") or row.get("screen") == "invalid":
                    continue
                if row.get("template_id") and row["template_id"] != fingerprint:
                    continue
                try:
                    name, generation, _ = row["name"].rsplit("_", 2)
                    if name != process.process_name:
                        continue
                    gene = {p: row[p.strip("<>")] for p in process.alpha_space}
                    if any(v not in process.alpha_space[p] for p, v in gene.items()):
                        continue
                    payload = process.payload_for(gene)
                    if row["expression"].strip() != payload["regular"].strip():
                        continue
                    if any(row.get(k) and row[k] != str(v) for k, v in payload["settings"].items()):
                        continue
                    fit, sh, to, corr = (float(row[k]) for k in
                                         ("fitness", "sharpe", "turnover", "max_corr_vs_active"))
                    if not all(map(math.isfinite, (fit, sh, to, corr))) or abs(sh) > 6 or abs(corr) > 1:
                        continue
                    if row.get("active_complete") == "False":
                        continue
                    # Dense label even when the dataset has zero successful submissions.
                    floor = float(row.get("sharpe_limit") or process.scorer.min_sharpe)
                    if not math.isfinite(floor) or floor <= 0:
                        continue
                    gap = metric_gap(fit, sh, to, min_sharpe=max(process.scorer.min_sharpe, floor))
                    if abs(corr) >= process.scorer.corr_threshold:
                        gap += .3 + 3 * (abs(corr) - process.scorer.corr_threshold)
                    utility = -gap + .05 * math.tanh(fit)
                    examples.append(Example((index, int(generation)), payload_key(payload), gene, utility))
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
    unique = {}
    for ex in sorted(examples, key=lambda x: x.block):
        unique.setdefault(ex.key, ex)
    return list(unique.values())


class ProposalModel:
    def __init__(self, examples):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.pipeline import make_pipeline

        self.model = make_pipeline(DictVectorizer(), RandomForestRegressor(
            n_estimators=120, min_samples_leaf=4, random_state=42, n_jobs=1))
        self.model.fit([features(e.gene) for e in examples], [e.utility for e in examples])

    def predict(self, genes):
        return self.model.predict([features(g) for g in genes])


def train(process, paths):
    """Hold out whole later generations before deciding whether to enable ranking."""
    examples = load_examples(process, paths)
    blocks = sorted({e.block for e in examples})
    print(f"[surrogate] {len(examples)} unique compatible examples, {len(blocks)} generation blocks")
    if len(examples) < 80 or len(blocks) < 3:
        print("[surrogate] insufficient history, using GA only")
        return None
    cutoff = blocks[-math.ceil(.2 * len(blocks))]
    earlier = [e for e in examples if e.block < cutoff]
    later = [e for e in examples if e.block >= cutoff]
    if len(earlier) < 50 or len(later) < 15:
        print("[surrogate] insufficient forward split, using GA only")
        return None
    pred = ProposalModel(earlier).predict([e.gene for e in later])
    actual = np.array([e.utility for e in later])
    k = math.ceil(len(later) / 5)
    gain = actual[np.argsort(-pred)[:k]].mean() - actual.mean()
    print(f"[surrogate] train={len(earlier)}, holdout={len(later)}, top-{k} utility gain={gain:.4f}")
    if np.ptp(pred) < 1e-8 or gain <= 0:
        print("[surrogate] no forward ranking gain, using GA only")
        return None
    return ProposalModel(examples)
