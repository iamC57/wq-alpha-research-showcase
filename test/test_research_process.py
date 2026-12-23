"""src/research_process.py 的單元測試——目前只測 gene_for()(2026-08-23新加的方法,
給結果CSV記錄每支alpha的基因組合用,訓練surrogate model要靠它)。GA本身跑模擬/算分數
需要真實session或網路,不在這裡測。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.research_process import GeneticAlgorithmProcess  # noqa: E402


def make_process():
    return GeneticAlgorithmProcess(
        name="test",
        scorer=Mock(),
        alpha_template="<x>",
        alpha_space={"<x>": ["a", "b"]},
        alpha_settings={},
    )


class TestGeneFor(unittest.TestCase):
    def test_finds_gene_across_multiple_generations(self):
        process = make_process()
        process._generation_genes = [
            {"test_0_0": {"<x>": "a"}, "test_0_1": {"<x>": "b"}},
            {"test_1_0": {"<x>": "b"}},
        ]
        self.assertEqual(process.gene_for("test_0_1"), {"<x>": "b"})
        self.assertEqual(process.gene_for("test_1_0"), {"<x>": "b"})

    def test_unknown_name_returns_empty_dict(self):
        process = make_process()
        process._generation_genes = [{"test_0_0": {"<x>": "a"}}]
        self.assertEqual(process.gene_for("does_not_exist"), {})


if __name__ == "__main__":
    unittest.main()
