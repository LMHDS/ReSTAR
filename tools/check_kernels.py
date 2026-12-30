"""Run the release's GPU correctness checks without a test-runner dependency."""
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from restar_kernels.runtime import resolve_arch
from tools.runtime_info import runtime_info
import os,json
resolve_arch(os.environ.get('RESTAR_ARCH','auto'))
print(json.dumps(runtime_info(),indent=2),flush=True)
from restar_kernels.attention.cuda_histogram import _extension
_extension()
print('PASS CUDA selector extension compilation/import',flush=True)
for name in ('test_exact_norm_rope_fusion','test_attention_state_merge','test_osr_portable'):
 scope=runpy.run_path(str(root/'tests'/f'{name}.py'))
 for key,fn in scope.items():
  if key.startswith('test_') and callable(fn):
   fn();print('PASS',key,flush=True)
runpy.run_path(str(root/'tests/test_riq_restoration.py'),run_name='__main__')
