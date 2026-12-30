#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
arch="${RESTAR_ARCH:-auto}"
if [[ "${1:-}" == "--arch" ]]; then arch="$2"; shift 2; fi
if [[ $# -eq 0 ]]; then echo 'usage: deploy/run.sh [--arch auto|sm90|sm120] python tools/generate.py ...' >&2; exit 2; fi
python_bin="${RESTAR_PYTHON:-$1}"
export PYTHONPATH="${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"
python_prefix="$("${python_bin}" -c 'import sys; print(sys.prefix)')"
export PATH="${python_prefix}/bin:${PATH}"
# Optional Transformer Engine/PEFT imports need the installed cuDNN libraries
# visible to the dynamic loader at process startup. Keep an existing venv shim
# and its actual cuDNN library directory together; no global linker changes.
cudnn_paths="$("${python_bin}" - <<'PY'
import site, sys
from pathlib import Path
paths = [Path(sys.prefix) / 'te_lib']
paths += [Path(p) / 'nvidia' / 'cudnn' / 'lib'
          for p in site.getsitepackages() + [site.getusersitepackages()]]
print(':'.join(dict.fromkeys(str(p) for p in paths if p.is_dir())))
PY
)"
if [[ -n "${cudnn_paths}" ]]; then
  export LD_LIBRARY_PATH="${cudnn_paths}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
ninja_bin="$("${python_bin}" -c 'import importlib.util; print(getattr(__import__("ninja"), "BIN_DIR", "") if importlib.util.find_spec("ninja") else "")')"
if [[ -n "${ninja_bin}" ]]; then export PATH="${ninja_bin}:${PATH}"; fi
if [[ -n "${CUDA_HOME:-}" ]]; then export PATH="${CUDA_HOME}/bin:${PATH}"; fi
triton_overlay="${RESTAR_TRITON_OVERLAY:-${python_prefix}/restar-triton36}"
if [[ -d "${triton_overlay}/triton" ]]; then
  export PYTHONPATH="${triton_overlay}:${PYTHONPATH}"
fi
arch="$("${python_bin}" "${repo_root}/deploy/check_arch.py" --arch "${arch}")"
export RESTAR_ARCH="${arch}"
export OSR_KERNEL_ARCH="${arch}"
export OSR_KERNEL_BACKEND=cute
export OSR_KERNEL_STRICT=1
export FLASHINFER_DISABLE_VERSION_CHECK=1
if [[ "${arch}" == sm90 ]]; then
  export FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-9.0a}"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
else
  export FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-12.0a}"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
fi
cache_root="${RESTAR_CACHE_ROOT:-${HOME}/.cache/restar}/${arch}"
mkdir -p "${cache_root}"/{triton,torch_extensions,cuda}
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${cache_root}/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${cache_root}/torch_extensions}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${cache_root}/cuda}"
exec "$@"
