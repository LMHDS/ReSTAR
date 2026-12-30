#!/usr/bin/env bash
set -euo pipefail
export PATH="${CUDA_HOME:-/usr/local/cuda-12.8}/bin:${PATH}"
if [[ $# -eq 0 ]]; then echo 'usage: bash tools/run_h200_sm90.sh python tools/generate.py ...' >&2; exit 2; fi
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_cmd="${RESTAR_PYTHON:-$1}"
python_prefix="$("$python_cmd" -c 'import sys; print(sys.prefix)')"
triton_overlay="${RESTAR_H200_TRITON_OVERLAY:-${RESTAR_TRITON_OVERLAY:-${python_prefix}/restar-triton36}}"
cuda129_overlay="${RESTAR_H200_CUDA129_OVERLAY:-}"
cuda_runtime_lib="${RESTAR_H200_CUDA_LIB:-${CUDA_HOME:-/usr/local/cuda-12.8}/targets/x86_64-linux/lib}"
cuda_cublas_lib="${cuda_runtime_lib}"
cuda_nvrtc_lib=""
te_compat_lib="${RESTAR_H200_TE_LIB:-${python_prefix}/te_lib}"
cudnn_runtime_lib="${RESTAR_H200_CUDNN_LIB:-}"
if [[ -z "$cudnn_runtime_lib" ]]; then
  cudnn_runtime_lib="$("$python_cmd" - <<'PYTHON'
import site
from pathlib import Path
paths = [Path(p) / "nvidia/cudnn/lib" for p in site.getsitepackages() + [site.getusersitepackages()]]
print(next((p for p in paths if p.is_dir()), ""))
PYTHON
)"
fi

if [[ -n "${cuda129_overlay}" ]]; then
  cuda_runtime_lib="${cuda129_overlay}/nvidia/cuda_runtime/lib"
  cuda_cublas_lib="${cuda129_overlay}/nvidia/cublas/lib"
  cuda_nvrtc_lib="${cuda129_overlay}/nvidia/cuda_nvrtc/lib"
fi

if [[ ! -d "${triton_overlay}/triton" ]]; then
  echo "missing H200 Triton overlay: ${triton_overlay}" >&2
  echo "set RESTAR_H200_TRITON_OVERLAY to the Triton 3.6 target directory" >&2
  exit 2
fi

export PYTHONPATH="${triton_overlay}:${repo_root}:${repo_root}/restar_kernels${PYTHONPATH:+:${PYTHONPATH}}"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-9.0a}"

# Reuse per-user JIT artifacts across runs. Override these paths on hosts
# with a small /dev/shm mount.
cache_root="${RESTAR_H200_CACHE_ROOT:-/dev/shm/restar_h200_cache/${USER}}"
tmp_root="${RESTAR_H200_TMP_ROOT:-/dev/shm/restar_h200_tmp/${USER}}"
mkdir -p "${cache_root}/triton" "${cache_root}/torch_extensions" \
         "${cache_root}/cuda" "${cache_root}/xdg" "${tmp_root}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${cache_root}/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${cache_root}/torch_extensions}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${cache_root}/cuda}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${cache_root}/xdg}"
export TMPDIR="${TMPDIR:-${tmp_root}}"

# Transformer Engine 2.4 is built against the CUDA 12.8 cuBLASLt API on this
# H200 host, while Torch 2.5.1+cu124 normally loads its bundled CUDA 12.4
# libraries first.  The ABI mismatch does not fail at import time; every FP8
# GEMM instead reaches cuBLASLt and reports CUBLAS_STATUS_INVALID_VALUE.  Merely
# prepending LD_LIBRARY_PATH is insufficient because Torch's libraries are
# already resident by the time TE is imported, so preload the matching pair at
# process start.  Keep this local to the SM90 launcher rather than changing the
# user's global environment.
if [[ "${RESTAR_H200_PRELOAD_CUBLAS:-1}" == "1" ]]; then
  cublas_so="${cuda_cublas_lib}/libcublas.so.12"
  cublaslt_so="${cuda_cublas_lib}/libcublasLt.so.12"
  if [[ ! -r "${cublas_so}" || ! -r "${cublaslt_so}" ]]; then
    echo "missing cuBLAS runtime under ${cuda_cublas_lib}" >&2
    echo "set RESTAR_H200_CUDA_LIB to the matching CUDA library directory" >&2
    exit 2
  fi
  preload_libs="${cublas_so}:${cublaslt_so}"
  if [[ -n "${cuda129_overlay}" ]]; then
    cudart_so="${cuda_runtime_lib}/libcudart.so.12"
    if [[ ! -r "${cudart_so}" ]]; then
      echo "missing CUDA runtime under ${cuda_runtime_lib}" >&2
      exit 2
    fi
    preload_libs="${cudart_so}:${preload_libs}"
  fi
  export LD_PRELOAD="${preload_libs}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

for runtime_dir in "${cuda_runtime_lib}" "${cuda_cublas_lib}" "${cuda_nvrtc_lib}" \
                   "${te_compat_lib}" "${cudnn_runtime_lib}"; do
  if [[ -d "${runtime_dir}" ]]; then
    export LD_LIBRARY_PATH="${runtime_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi
done

exec "$@"
