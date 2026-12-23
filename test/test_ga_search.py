import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.alpha import Alpha, AlphaStage
from src.alpha_list import AlphaList
from src.ga_search import export_results
from src.operator_check import check_operators
from src.research_process import GeneticAlgorithmProcess
from src.scorer import SubmissionScorer
from src.simulation_cache import SimulationCache, payload_key
from src.surrogate import features, load_examples, template_id, train


def process(n=80, **kwargs):
    return GeneticAlgorithmProcess(
        "demo", SubmissionScorer(), "ts_rank(x, <window>)",
        {"<window>": [str(i + 1) for i in range(n)]},
        {"region": "USA", "universe": "TOP3000", "delay": 1}, **kwargs)


def result(aid="one"):
    return {"id": aid, "is": {"fitness": 1.1, "sharpe": 1.5, "turnover": .1, "margin": .001}}


def complete(batch, on_stall=None):
    for a in batch._alphas:
        a._json.update(stage=AlphaStage.COMPLETE.value, result=result(a.name))


class TestSimulationCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "research" / "cache.sqlite"
        self.payload = {"regular": " x ", "settings": {"decay": 1, "region": "USA"}, "type": "REGULAR"}
        # No access to any local worker queue.
        patcher = patch.object(AlphaList, "check_alpha_stage", return_value=AlphaStage.NONE)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_request_identity(self):
        key = payload_key(self.payload)
        self.assertEqual(key, payload_key({"type": "REGULAR", "regular": "x",
                                         "settings": {"region": "USA", "decay": 1}}))
        for change in ({"regular": "y"}, {"type": "SUPER"}, {"settings": {"decay": 2, "region": "USA"}},
                       {"settings": {"decay": 1, "region": "CHN"}}):
            self.assertNotEqual(key, payload_key(self.payload | change))

    def test_batch_memory_disk_and_isolation(self):
        fetch = Mock(return_value=result("one"))
        cache = SimulationCache(self.path, scope="a:day1", fetch_result=fetch)
        one, two = Alpha("one", self.payload), Alpha("two", self.payload)
        with patch.object(AlphaList, "sim_and_wait", autospec=True, side_effect=complete) as sim:
            a, b = cache.evaluate([one, two])
            self.assertEqual(len(sim.call_args.args[0]._alphas), 1)
            self.assertEqual(b.name, "two")
            a.result["is"]["fitness"] = 9
            self.assertEqual(b.result["is"]["fitness"], 1.1)
            again = cache.evaluate([Alpha("elite", self.payload)])[0]
            self.assertEqual(again.result["is"]["fitness"], 1.1)
            self.assertEqual(cache.counts, {"simulated": 1, "batch": 1, "memory": 1})
            fetch.assert_not_called()
            fetch.return_value["is"]["fitness"] = .8
            disk = SimulationCache(self.path, scope="a:day1", fetch_result=fetch)
            self.assertEqual(disk.evaluate([two])[0].result["is"]["fitness"], .8)
            fetch.assert_called_once_with("one")
            self.assertEqual(sim.call_count, 1)
            for scope in ("a:day2", "b:day1"):
                SimulationCache(self.path, scope=scope, fetch_result=fetch).evaluate([two])
            self.assertEqual(sim.call_count, 3)

    def test_errors_and_missing_metrics_not_cached(self):
        cache = SimulationCache(self.path, scope="a", fetch_result=Mock())
        for stage, data in [(AlphaStage.ERROR, {"error": "cancelled"}), (AlphaStage.COMPLETE, {}),
                            (AlphaStage.COMPLETE, result(None)), (AlphaStage.COMPLETE, result() | {"status": "FAIL"})]:
            with patch.object(AlphaList, "sim_and_wait"):
                a = Alpha("a", self.payload, stage, data)
                self.assertEqual(cache.evaluate([a, a])[1].stage, stage)
                self.assertFalse(cache.memory)
        self.assertEqual(cache.counts["simulated"], 4)

    def test_refresh_failure_does_not_trigger_new_simulation(self):
        fetch = Mock(side_effect=TimeoutError)
        with patch.object(AlphaList, "sim_and_wait", autospec=True, side_effect=complete) as sim:
            for trial in range(2):
                cache = SimulationCache(self.path, scope="a", fetch_result=fetch)
                if not trial:
                    cache.evaluate([Alpha("one", self.payload)])
                else:
                    with self.assertRaises(TimeoutError):
                        cache.evaluate([Alpha("two", self.payload)])
            sim.assert_called_once()

    def test_partial_configuration_elite_reuse_and_checkpoints(self):
        seen = []
        ga = process(ga_config={"generation": 3, "population": 6}, on_generation=seen.append)
        with patch.object(AlphaList, "sim_and_wait", new=complete):
            ga.run()
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(ga.cache.counts, {"simulated": 14, "memory": 4})
        self.assertEqual(len(ga.completed), 14)
        self.assertEqual(len(ga._alpha_lists[-1].get_alphas()), 6)
        self.assertEqual(ga.gene_for("demo_0_0"), ga.gene_for("demo_1_0"))
        path = Path(self.tmp.name) / "run.csv"
        rows = export_results(ga, path, lambda expr, gene: "test")
        self.assertEqual(len(rows), 14)
        self.assertEqual(rows[0]["margin"], .001)
        self.assertTrue(all(not r["shortlisted"] for r in rows))
        self.assertTrue(path.with_name("run.shortlist.csv").exists())

    def test_finite_space_and_no_success(self):
        ga = process(1, ga_config={"generation": 20, "population": 8})
        with patch.object(AlphaList, "sim_and_wait", new=complete):
            ga.run()
        self.assertEqual(ga.cache.counts["simulated"], 1)
        failed = process(ga_config={"generation": 3, "population": 2})
        with patch.object(AlphaList, "sim_and_wait") as sim:
            failed.run()
            sim.assert_called_once()
        self.assertEqual(failed.completed, {})

    def test_operator_preflight(self):
        with self.assertRaises(ValueError):
            check_operators("<op>(x)", {"<op>": ["ts_rank", "tanh"]})
        with self.assertRaises(ValueError):
            check_operators("rank(" * 8 + "<leg>" + ")" * 8, {"<leg>": ["rank(x)"]}, max_operators=8)
        check_operators("rank(" * 8 + "x" + ")" * 8, {}, max_operators=8)


class TestSurrogate(unittest.TestCase):
    def test_numeric_and_categorical_genes(self):
        self.assertEqual(features({"<days_1>": "21", "<sign>": "-1", "<denominator>": "1"}),
                         {"days_1": 21., "sign": "-1", "denominator": "1"})

    def test_exploration_and_prescreen_size(self):
        model = Mock()
        model.predict.side_effect = lambda genes: [int(g["<window>"]) for g in genes]
        ga = process(surrogate=model)
        with patch.object(ga, "_random_gene", side_effect=[{"<window>": str(i)} for i in range(1, 51)]):
            genes = ga._propose(10, [])
        self.assertEqual(len(model.predict.call_args.args[0]), 48)
        self.assertEqual([int(g["<window>"]) for g in genes], [1, 2, 50, 49, 48, 47, 46, 45, 44, 43])

    def test_history_compatibility_forward_validation_and_fallback(self):
        ga = process(100)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.csv"
            rows = []
            for i in range(100):
                # Each block spans the range. The file is deliberately sorted by gene.
                rows.append(dict(name=f"demo_{i % 10}_{i // 10}", window=i + 1, alpha_id=f"id{i}",
                                 expression=f"ts_rank(x, {i+1})", fitness=i / 100, sharpe=1.5,
                                 turnover=.1, max_corr_vs_active=.8 if i < 10 else .2,
                                 template_id=template_id(ga)))

            def save(items):
                with path.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0])
                    w.writeheader()
                    w.writerows(items)

            save(rows[:20] + [rows[20] | {key: val} for key, val in [
                ("alpha_id", ""), ("template_id", "other"), ("expression", "different"),
                ("fitness", "nan"), ("max_corr_vs_active", ""), ("name", "other_0_0")]])
            examples = load_examples(ga, [path, path])
            self.assertEqual(len(examples), 20)
            self.assertEqual(examples[0].block, (0, 0))
            self.assertIsNone(train(ga, [path]))
            save(rows)
            model = train(ga, [path])
            self.assertIsNotNone(model)
            a, b = model.predict([{"<window>": "10"}, {"<window>": "92"}])
            self.assertLess(a, b)
            save([r | {"fitness": .5, "max_corr_vs_active": .2} for r in rows])
            self.assertIsNone(train(ga, [path]))
