import math
import random
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from .alpha import Alpha, AlphaStage
from .alpha_list import AlphaList
from .simulation_cache import SimulationCache, payload_key


class ResearchProcessBase(ABC):
    def __init__(self, process_name: str, scorer, additional_scorers: Optional[list] = None, on_stall=None, cache=None):
        self.process_name = process_name
        self.scorer = scorer
        self.additional_scorers = additional_scorers or []
        self._alpha_lists: List[AlphaList] = []
        self._score_lists: List[Dict[str, float]] = []
        self.on_stall = on_stall
        self.cache = cache if cache is not None else SimulationCache()
        self.completed: Dict[str, Alpha] = {}

    def generate_alpha_name(self, gen: int, i: int) -> str:
        return f"{self.process_name}_{gen}_{i}"

    def sim_alphas(self, alphas: List[Alpha]):
        slots = self.cache.evaluate(alphas, on_stall=self.on_stall)
        alpha_list = AlphaList(slots, [a.name for a in slots])
        self._alpha_lists.append(alpha_list)
        scores = {}
        for alpha in slots:
            if alpha.stage != AlphaStage.COMPLETE:
                continue
            score = self.scorer.score(alpha)
            scores[alpha.name] = score
            alpha.result["search_score"] = score
        check_generation = getattr(self.scorer, "check_generation", None)
        if check_generation is not None:
            check_generation(slots, scores)
        for alpha in slots:
            if alpha.name not in scores:
                continue
            # Keep the first name/generation for forward splits, but publish later
            # checks on an elite under its original row too.
            original = self.completed.setdefault(payload_key(alpha.payload), alpha)
            if original is not alpha:
                source = original.result["cache_source"]
                original.result.update(alpha.result, cache_source=source)
        self._score_lists.append(scores)
        return alpha_list, scores

    @abstractmethod
    def run(self):
        ...


class GeneticAlgorithmProcess(ResearchProcessBase):
    DEFAULT_GA_CONFIG = {
        "generation": 15,
        "population": 50,
        "select_rate": 0.5,
        "mutation_prob": 0.05,
        # 2026-08-22 加:菁英保留數。之前完全沒有 elitism——每一代都是子代重新交配突變出來的,
        # 上一代找到的最佳個體沒有保證原封不動存活下去,理論上最佳分數不是單調上升的。
        # 現在每代開頭把分數最高的 elite_count 個基因原封不動搬進下一代,其餘用交配突變補滿。
        "elite_count": 2,
        "exploration": .2,
        "pool_factor": 5,
        "patience": 0,
    }

    def __init__(
        self,
        name: str,
        scorer,
        alpha_template: str,
        alpha_space: Dict[str, List[str]],
        alpha_settings: dict,
        ga_config: Optional[dict] = None,
        on_generation=None,
        on_stall=None,
        cache=None,
        surrogate=None,
    ):
        super().__init__(name, scorer, on_stall=on_stall, cache=cache)
        self.template = alpha_template
        self.alpha_space = alpha_space
        self.alpha_settings = alpha_settings
        self.ga_config = {**self.DEFAULT_GA_CONFIG, **(ga_config or {})}
        cfg = self.ga_config
        if any(cfg[k] < 1 for k in ("population", "generation", "pool_factor")):
            raise ValueError("population, generation and pool_factor must be positive")
        if any(not 0 <= cfg[k] <= 1 for k in ("mutation_prob", "select_rate", "exploration")):
            raise ValueError("GA probabilities must be within [0, 1]")
        if cfg["elite_count"] < 0 or cfg["patience"] < 0 or any(not v for v in alpha_space.values()):
            raise ValueError("Invalid elite_count, patience or empty gene domain")
        self.surrogate = surrogate
        self._generation_genes: List[Dict[str, Dict[str, str]]] = []
        # 2026-08-24 加:GLB平台壅塞或本地意外(誤刪DB_PATH)都可能讓run卡在中途永遠回不來,
        # 而CSV原本只在全部世代跑完才寫一次——中途卡死等於前面每一代真實花掉的模擬額度全部
        # 拿不回來。這個callback讓呼叫端(run script)可以每跑完一代就自己選擇寫一次增量CSV。
        self.on_generation = on_generation

    def _generate_expr(self, gene: Dict[str, str]) -> str:
        expr = self.template
        for placeholder, value in gene.items():
            expr = expr.replace(placeholder, str(value))
        return expr

    def _random_gene(self) -> Dict[str, str]:
        return {placeholder: random.choice(values) for placeholder, values in self.alpha_space.items()}

    def _generate_settings(self, gene: Dict[str, str]) -> dict:
        """Settings whose fixed value is itself one of the template placeholders
        (e.g. "decay": "<decay>") get evolved by the GA too, not just the expression."""
        settings = dict(self.alpha_settings)
        for key, value in settings.items():
            if isinstance(value, str) and value in self.alpha_space:
                gene_value = gene[value]
                try:
                    settings[key] = float(gene_value) if "." in gene_value else int(gene_value)
                except (TypeError, ValueError):
                    settings[key] = gene_value
        return settings

    def payload_for(self, gene):
        return {"type": "REGULAR", "settings": self._generate_settings(gene),
                "regular": self._generate_expr(gene)}

    def _generation_iter(self, gen_i: int, genes: List[Dict[str, str]]):
        names = [self.generate_alpha_name(gen_i, i) for i in range(len(genes))]
        self._generation_genes.append(dict(zip(names, genes)))
        _, scores = self.sim_alphas([Alpha(name, self.payload_for(gene)) for name, gene in zip(names, genes)])
        if self.on_generation is not None:
            self.on_generation(gen_i)
        return scores

    def _select(self, scores: Dict[str, float]) -> List[str]:
        # select_rate was a quantile cutoff. Resolve ties deterministically.
        ranked = sorted(scores, key=scores.get, reverse=True)
        count = max(1, math.ceil(len(ranked) * (1 - self.ga_config["select_rate"])))
        choose_parents = getattr(self.scorer, "parents", None)
        if choose_parents is not None:
            by_name = {a.name: a for a in self._alpha_lists[-1].get_alphas().values()}
            return [a.name for a in choose_parents([by_name[n] for n in ranked], count)]
        return ranked[:count]

    def _crossover(self, parent_genes: List[Dict[str, str]]) -> Dict[str, str]:
        return {placeholder: random.choice(parent_genes)[placeholder] for placeholder in self.alpha_space}

    def _mutate(self, gene: Dict[str, str]) -> Dict[str, str]:
        mutated = dict(gene)
        for placeholder, values in self.alpha_space.items():
            if random.random() < self.ga_config["mutation_prob"]:
                mutated[placeholder] = random.choice(values)
        return mutated

    def gene_for(self, name: str) -> Dict[str, str]:
        """給定 alpha 名稱,回傳它的基因組合(給結果CSV記錄用,訓練surrogate model要靠這個)。"""
        for gen_genes in self._generation_genes:
            if name in gen_genes:
                return gen_genes[name]
        return {}

    def _propose(self, count, parents):
        """Bound retries in small spaces. Never fill unused slots with old simulations."""
        if count <= 0:
            return []
        cfg = self.ga_config
        target = count * cfg["pool_factor"] if self.surrogate is not None else count
        explore = min(count, math.ceil(count * cfg["exploration"]))
        pool = {}
        for attempt in range(25 * target):
            if len(pool) == target:
                break
            # Reserve independent immigrants before breeding. If the parents have
            # converged, spend the remaining proposal attempts on random draws.
            if not parents or len(pool) < explore or attempt >= 10 * target:
                gene = self._random_gene()
            else:
                pair = random.sample(parents, min(2, len(parents)))
                gene = self._mutate(self._crossover(pair))
            key = payload_key(self.payload_for(gene))
            if key not in self.cache.memory:
                pool.setdefault(key, gene)
        genes = list(pool.values())
        if self.surrogate is None or len(genes) <= count or explore == count:
            return genes[:count]
        choices = genes[explore:]
        predictions = self.surrogate.predict(choices)
        ranked = sorted(zip(predictions, choices), key=lambda item: item[0], reverse=True)
        return genes[:explore] + [g for _, g in ranked[:count - explore]]

    def run(self):
        cfg = self.ga_config
        parents = []
        best, stale = -math.inf, 0
        for gen_i in range(cfg["generation"]):
            # Leave at least one slot for exploration, even in tiny pilots.
            elites = parents[:min(cfg["elite_count"], cfg["population"] - 1)]
            children = self._propose(cfg["population"] - len(elites), parents)
            if not children:
                print("No new payloads found within proposal budget. Stopping.")
                break
            scores = self._generation_iter(gen_i, elites + children)
            new_names = list(self._generation_genes[-1])[len(elites):]
            if not any(name in scores for name in new_names):
                print("No new successful simulations. Stopping.")
                break
            if max(scores.values()) > best:
                best, stale = max(scores.values()), 0
            else:
                stale += 1
            if cfg["patience"] and stale >= cfg["patience"]:
                print(f"No score improvement for {stale} generations. Stopping.")
                break
            parents = [self._generation_genes[-1][n] for n in self._select(scores)]
