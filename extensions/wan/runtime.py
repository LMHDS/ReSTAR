"""Environment and pinned-upstream helpers for the optional Wan extension."""
import json, os, sys
from pathlib import Path
from models.common import ROOT, source_revision

def configure_attention(model, arch='auto', *, capability=None):
    from restar_kernels.runtime import resolve_arch
    if model != 'wan':
        raise ValueError('This extension supports Wan2.2 only')
    selected = resolve_arch(arch, capability=capability)
    if selected != 'sm90':
        raise RuntimeError('The Wan2.2 extension is validated on SM90 only')
    for key in list(os.environ):
        if key.startswith(('INFINITYSTAR_', 'OSR_KERNEL_', 'OSR_SM90_', 'OSR_SM120_', 'OSR_EXEC_', 'RIQ_CUDA_')):
            os.environ.pop(key)
    settings = json.loads((ROOT/'configs/attention.json').read_text())
    model_settings = Path(__file__).resolve().parent/'attention.json'
    if model_settings.is_file():settings.update(json.loads(model_settings.read_text()))
    settings.update(json.loads((ROOT/'configs/hardware'/f'{selected}.json').read_text())['environment'])
    os.environ.update(settings)
    os.environ['TIME_BENCH'] = '0'
    return settings

def upstream_spec(model):
    return json.loads((Path(__file__).resolve().parent/'upstream.json').read_text())

def use_upstream(model, path=None):
    path = Path(path or ROOT/'third_party'/model).expanduser().resolve()
    spec = upstream_spec(model)
    for name in spec['required_files']:
        if not (path/name).is_file():
            raise FileNotFoundError(f'Missing {path/name}; run python -m extensions.wan.setup_model')
    revision = source_revision(path)
    if revision['commit'] != spec['commit'] or revision['dirty']:
        raise RuntimeError(f'Expected clean {model} upstream at {spec["commit"]}; got {revision}')
    # Put only the requested upstream on the import path. Shared kernels continue
    # to come from this repository, never a historical experiment snapshot.
    for name in reversed(spec['python_paths']):
        sys.path.insert(0, str(path/name))
    if model == 'wan':
        # Official wan.__init__ eagerly imports unrelated speech/animation stacks.
        # Mount its package path, then import unchanged T2V submodules on demand.
        import importlib.machinery
        import importlib.util
        existing = sys.modules.get('wan')
        package_path = str(path/'wan')
        if existing is not None:
            if list(existing.__path__) != [package_path]:
                raise RuntimeError('A different Wan checkout is already imported')
        else:
            spec = importlib.machinery.ModuleSpec('wan', loader=None, is_package=True)
            spec.submodule_search_locations = [package_path]
            package = importlib.util.module_from_spec(spec)
            package.__file__ = str(path/'wan/__init__.py')
            sys.modules['wan'] = package
    return path
