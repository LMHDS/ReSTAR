"""Exercise the model selector and its consistency checks without CUDA."""
import ast
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
MODEL = BASE / "models" / "infinitystar" / "infinity"


def selector(baseline):
    spec = importlib.util.spec_from_file_location("model_selector", MODEL / "impl.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, {"INFINITYSTAR_BASELINE": str(int(baseline))}):
        spec.loader.exec_module(module)
    return module


class ModelSelectionTests(unittest.TestCase):
    def test_implementations(self):
        for baseline, suffix in ((False, "_restar"), (True, "")):
            impl = selector(baseline)
            self.assertEqual(impl.impl_name(), "baseline" if baseline else "restar")
            model = {"model_impl": impl.impl_name()}
            for field, name in (("basic_module", "models.basic"),
                                ("infinity_module", "models.infinity"),
                                ("schedule_module", "schedules.infinity_elegant")):
                self.assertTrue((MODEL / (name.replace(".", "/") + suffix + ".py")).is_file())
                model[field] = "infinity." + name + suffix
            impl.check_manifest(model)
            with self.assertRaises(RuntimeError):
                impl.check_manifest(dict(model, basic_module="infinity.models.basic" +
                                         ("_restar" if baseline else "")))

    def test_no_sparse_plan_with_upstream_model(self):
        impl = selector(True)
        with self.assertRaises(RuntimeError):
            impl.check_manifest({"model_impl": "baseline", "restar_plan": "plan.json"})

    def test_internal_import_paths(self):
        for source in BASE.rglob("*.py"):
            if set(source.relative_to(BASE).parts) & {".venv", ".git", ".local", "third_party"}:
                continue
            for node in ast.walk(ast.parse(source.read_text())):
                names = []
                if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    names = [node.module]
                elif isinstance(node, ast.Import):
                    names = [entry.name for entry in node.names]
                for name in names:
                    root = name.split(".")[0]
                    if root in ("restar", "restar_kernels", "infinity", "tools", "models", "extensions"):
                        location = MODEL.parent if root == "infinity" else BASE
                        path = location.joinpath(*name.split("."))
                        self.assertTrue(path.with_suffix(".py").is_file() or path.is_dir(),
                                        f"{source} imports missing {name}")


if __name__ == "__main__":
    unittest.main()
