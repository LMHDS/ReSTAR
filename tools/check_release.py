"""Validate the paper source tree and presets without a GPU or checkpoints."""
import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def managed(path):
    parts = path.relative_to(ROOT).parts
    return not any(p in ('.git', '__pycache__', '.venv', '.local', 'third_party') for p in parts)

def main():
    from models.registry import MODELS
    from models.infinitystar.generate import configure
    assert set(MODELS) == {'infinitystar'}
    required = ['restar/riq/codec.py', 'restar/riq/attention.py',
                'restar/runtime/source_sparse_attention.py',
                'restar_kernels/attention/sm90/riq_mainloop.py',
                'models/infinitystar/generate.py', 'models/infinitystar/pipeline.py']
    for name in required:
        assert (ROOT/name).is_file(), name
    source = [p for p in ROOT.rglob('*.py') if managed(p)]
    for p in source:
        ast.parse(p.read_text(), filename=str(p))
    for directory in ('restar', 'restar_kernels', 'models', 'infinity', 'tools'):
        for p in (ROOT/directory).rglob('*.py'):
            tree = ast.parse(p.read_text())
            for node in ast.walk(tree):
                imports = ([n.name for n in node.names] if isinstance(node, ast.Import) else
                           [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
                assert not any(n.split('.')[0] in ('comparisons', 'extensions') for n in imports), p
    original = dict(os.environ)
    checked = 0
    try:
        for arch, capability in [('sm90', (9, 0)), ('sm120', (12, 0))]:
            cases = [('dense', '720p'), ('dense', '480p'), ('osr', '720p'),
                     ('osr', '480p'), ('osr_riq', '480p')]
            if arch == 'sm90':
                cases.append(('osr_fp8', '720p'))
            for method, resolution in cases:
                settings = configure(method, resolution, arch, capability=capability)
                plan = settings.get('INFINITYSTAR_OSR_PLAN')
                if plan:
                    assert (ROOT / plan).is_file(), (arch, method, plan)
                checked += 1
    finally:
        os.environ.clear()
        os.environ.update(original)
    for p in ROOT.rglob('*'):
        if managed(p) and p.is_file():
            assert p.suffix not in ('.pt', '.pth', '.safetensors', '.mp4', '.npy', '.npz', '.so', '.cubin', '.bin', '.pem', '.key'), p
    print(json.dumps({'passed': True, 'python_files_parsed': len(source),
                      'core_presets_checked': checked, 'default_model': 'infinitystar'}))

if __name__ == '__main__':
    main()
