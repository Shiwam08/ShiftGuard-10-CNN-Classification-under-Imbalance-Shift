"""Repository checks and optional small CPU model tests; no data or checkpoints needed."""
import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "experiments").glob("*.py"))


class SourceTests(unittest.TestCase):
    def test_all_experiments_compile(self):
        self.assertEqual(len(SCRIPTS), 3)
        for script in SCRIPTS:
            with self.subTest(script=script.name):
                source = script.read_text()
                compile(source, str(script), "exec")
                tree = ast.parse(source)
                funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
                self.assertIn("main", funcs)
                self.assertNotIn("weights_only=False", source)
                self.assertNotIn(":/Users/", source)

    def test_original_result_logs_exist(self):
        for name in ("train_v4", "train_v5", "ensemble"):
            self.assertTrue((ROOT / "results" / f"{name}.log").is_file())

    def test_historical_metrics_are_in_logs(self):
        self.assertIn("Best val F1: 0.9556", (ROOT / "results/train_v4.log").read_text())
        self.assertIn("Best val F1: 0.9551", (ROOT / "results/train_v5.log").read_text())


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in
                        ("torch", "torchvision", "numpy", "pandas", "PIL", "sklearn")),
                     "Optional model dependencies are not installed")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        spec = importlib.util.spec_from_file_location("train_v5", ROOT / "experiments/train_v5.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_model_forward_shape(self):
        import torch
        model = self.module.WideResNet(depth=10, width=1).eval()
        with torch.no_grad():
            out = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(out.shape), (2, 10))
        self.assertTrue(torch.isfinite(out).all())

    def test_jsd_identical_logits(self):
        import torch
        logits = torch.randn(2, 10)
        self.assertAlmostEqual(self.module.jsd_loss(logits, logits).item(), 0.0, places=5)

    def test_soft_cross_entropy_matches_one_hot(self):
        import torch
        import torch.nn.functional as F
        logits = torch.randn(3, 10)
        labels = torch.tensor([0, 3, 9])
        loss = self.module.SoftCE()
        torch.testing.assert_close(loss(logits, labels), loss(logits, F.one_hot(labels, 10).float()))

    def test_tta_count(self):
        self.assertEqual(len(self.module.build_tta_transforms()), self.module.CFG.tta_n)


if __name__ == "__main__":
    unittest.main()
