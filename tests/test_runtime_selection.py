"""CPU checks: mismatched GPUs fail before kernel launch; method settings survive dispatch."""

import os
import sys
import subprocess
from pathlib import Path
import unittest

from restar_kernels.runtime import resolve_arch
from models.infinitystar.generate import configure


class RuntimeSelection(unittest.TestCase):
    def setUp(self):
        self.env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env)

    def test_auto_and_explicit(self):
        for cap, name in [((9, 0), "sm90"), ((12, 0), "sm120")]:
            self.assertEqual(resolve_arch(capability=cap), name)
            self.assertEqual(resolve_arch(name.replace("sm", "sm_"), capability=cap), name)

    def test_mismatch(self):
        for request, cap in [("sm90", (12, 0)), ("sm120", (9, 0)), ("auto", (10, 0))]:
            with self.assertRaises(RuntimeError):
                resolve_arch(request, capability=cap)

    def test_method_preservation(self):
        a = configure("osr_riq", "480p", capability=(9, 0))
        b = configure("osr_riq", "480p", capability=(12, 0))
        keys = [k for k in a if k.startswith("INFINITYSTAR_")]
        self.assertEqual({k: a[k] for k in keys}, {k: b[k] for k in keys})
        self.assertEqual(b["OSR_KERNEL_ARCH"], "sm_120")
        self.assertEqual(a["OSR_KERNEL_ARCH"], "sm_90")
        self.assertNotIn("OSR_SM120_EXACT_ENABLED", configure("osr", "720p", capability=(9, 0)))
        self.assertNotIn("OSR_SM120_EXACT_ENABLED", os.environ)

    def test_unsupported_preset(self):
        with self.assertRaises(ValueError):
            configure("osr_fp8", "720p", capability=(12, 0))

    def test_osr_presets_use_the_same_selector(self):
        for cap in [(9, 0), (12, 0)]:
            for method, resolution in [("osr", "480p"), ("osr", "720p"), ("osr_riq", "480p")]:
                cfg = configure(method, resolution, capability=cap)
                self.assertEqual(cfg["INFINITYSTAR_OSR_SELECTOR_MATH"], "residual_rms_maxchannel")
                self.assertEqual(cfg["INFINITYSTAR_OSR_POLICY"], "source_factorized")
                self.assertEqual(cfg["INFINITYSTAR_OSR_ADMISSION"], "histogram")
                self.assertEqual(cfg["INFINITYSTAR_OSR_CORRECTION"], "zeroth")

    def test_dense_after_sparse_clears_routing(self):
        for cap in [(9, 0), (12, 0)]:
            configure("osr_riq", "480p", capability=cap)
            configure("dense", "480p", capability=cap)
            self.assertNotIn("INFINITYSTAR_OSR_PLAN", os.environ)
            self.assertEqual(os.environ["INFINITYSTAR_PERSISTENT_KV_ENABLE"], "0")

    def test_generation_timing_options(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "tools/generate.py", "--help"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        for option in ("--warmup", "--repeats", "--seed", "--output"):
            self.assertIn(option, result.stdout)


if __name__ == "__main__":
    unittest.main()
