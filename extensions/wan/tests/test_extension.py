"""CPU checks for the explicit Wan extension boundary and environment guards."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from extensions.wan.runtime import configure_attention

ROOT = Path(__file__).resolve().parents[3]

class WanExtensionTests(unittest.TestCase):
    def test_architecture_and_no_history_quantization(self):
        previous = dict(os.environ)
        try:
            os.environ['INFINITYSTAR_OSR_PLAN'] = 'stale-plan'
            settings = configure_attention('wan', capability=(9, 0))
            self.assertNotIn('INFINITYSTAR_OSR_PLAN', os.environ)
            self.assertEqual(settings['INFINITYSTAR_OSR_FUSED_CFG_QUERY_STATS'], '0')
            self.assertNotIn('INFINITYSTAR_RIQ_ENABLE', settings)
            with self.assertRaises(RuntimeError):
                configure_attention('wan', capability=(12, 0))
        finally:
            os.environ.clear()
            os.environ.update(previous)

    def test_extension_cli_needs_no_gpu_packages_for_help(self):
        for module in ('generate', 'download_weights', 'setup_model', 'check'):
            subprocess.run([sys.executable, '-m', f'extensions.wan.{module}', '--help'],
                           cwd=ROOT, check=True, capture_output=True, text=True)

if __name__ == '__main__':
    unittest.main()
