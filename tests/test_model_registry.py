"""The paper entry point defaults to InfinityStar and does not import extensions."""
import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from models.registry import split_model_args, require_arch

ROOT = Path(__file__).resolve().parents[1]

class RegistryTests(unittest.TestCase):
    def test_default_and_explicit_model(self):
        self.assertEqual(split_model_args(['--method', 'osr']),
                         ('infinitystar', ['--method', 'osr']))
        self.assertEqual(split_model_args(['--model', 'infinitystar', '--method', 'osr_riq']),
                         ('infinitystar', ['--method', 'osr_riq']))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            split_model_args(['--model', 'wan'])

    def test_model_arch_guard(self):
        self.assertEqual(require_arch('infinitystar', capability=(9, 0)), 'sm90')
        self.assertEqual(require_arch('infinitystar', capability=(12, 0)), 'sm120')
        with self.assertRaises(RuntimeError):
            require_arch('infinitystar', 'sm90', capability=(12, 0))

    def test_core_import_does_not_load_extensions_or_gpu_libraries(self):
        code = ('import sys; import tools.generate; import tools.download_weights; '
                'assert not any(x == "extensions" or x.startswith("extensions.") for x in sys.modules); '
                'assert "torch" not in sys.modules and "diffusers" not in sys.modules')
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)
        subprocess.run([sys.executable, 'tools/generate.py', '--help'], cwd=ROOT,
                       check=True, capture_output=True, text=True)

if __name__ == '__main__':
    unittest.main()
