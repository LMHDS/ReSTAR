"""Model capability checks without loading a model or GPU library."""
import argparse

MODELS = {
    'infinitystar': ('sm90', 'sm120'),
}

def split_model_args(args):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model', choices=MODELS, default='infinitystar')
    known, rest = parser.parse_known_args(args)
    return known.model, rest

def require_arch(model, requested='auto', *, capability=None):
    from restar_kernels.runtime import resolve_arch
    arch = resolve_arch(requested, capability=capability)
    if arch not in MODELS[model]:
        raise RuntimeError(f'{model} is validated only on {MODELS[model]}; detected {arch}')
    return arch
