#!/usr/bin/env bash
# Create a dedicated environment; never alter the active/global Python install.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
arch=""; venv_path=""; python_bin=python3; plan=0; model=infinitystar
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) arch="$2"; shift 2;;
    --venv) venv_path="$2"; shift 2;;
    --python) python_bin="$2"; shift 2;;
    --print-plan) plan=1; shift;;
    --model) model="$2"; shift 2;;
    *) echo "usage: deploy/setup.sh --arch sm90|sm120 --venv PATH [--model infinitystar|wan] [--python python3.10] [--print-plan]" >&2; exit 2;;
  esac
done
[[ "$arch" == sm90 || "$arch" == sm120 ]] || { echo '--arch must be sm90 or sm120' >&2; exit 2; }
[[ -n "$venv_path" ]] || { echo '--venv is required' >&2; exit 2; }
[[ "$model" == infinitystar || "$model" == wan ]] || { echo 'Unknown model' >&2; exit 2; }
[[ "$model" == infinitystar || "$arch" == sm90 ]] || { echo 'The selected non-InfinityStar deployment currently supports SM90 only' >&2; exit 2; }
if [[ "$arch" == sm90 ]]; then
  torch_version=2.5.1; vision_version=0.20.1; cuda_tag=cu124
  fa_version=2.7.4.post1
else
  torch_version=2.11.0; vision_version=0.26.0; cuda_tag=cu128
  fa_version=2.8.3.post1
fi
hardware_requirements="${repo_root}/deploy/${arch}/requirements.txt"
echo "Profile: $arch; torch=$torch_version/$cuda_tag; FlashAttention=$fa_version; destination=$venv_path"
if [[ "$plan" == 1 ]]; then
  cat "${hardware_requirements}"
  if [[ "$model" != infinitystar ]]; then cat "${repo_root}/extensions/${model}/requirements.txt"; fi
  exit 0
fi
[[ ! -e "$venv_path" ]] || { echo "Destination already exists: $venv_path (choose a new environment)" >&2; exit 2; }
command -v nvcc >/dev/null || { echo 'CUDA compiler required; put CUDA 12.8 bin on PATH and set CUDA_HOME' >&2; exit 2; }
"$python_bin" -m venv "$venv_path"
venv_path="$(cd "$venv_path" && pwd)"
py="$venv_path/bin/python"
export PATH="$venv_path/bin:$PATH"
"$py" -m pip install --upgrade pip setuptools wheel packaging ninja
"$py" -m pip install "torch==$torch_version+$cuda_tag" "torchvision==$vision_version+$cuda_tag" --index-url "https://download.pytorch.org/whl/$cuda_tag"
"$py" -m pip install -r "${repo_root}/requirements.txt" -r "${hardware_requirements}" "torch==$torch_version+$cuda_tag" "torchvision==$vision_version+$cuda_tag"
if [[ "$model" != infinitystar ]]; then
  "$py" -m pip install -r "${repo_root}/extensions/${model}/requirements.txt" -c "${hardware_requirements}" "torch==$torch_version+$cuda_tag" "torchvision==$vision_version+$cuda_tag"
fi
# Torch 2.5 declares Triton 3.1. Install the validated 3.6 overlay separately,
# as in the original Hopper setup, without changing Torch's dependency set.
if [[ "$arch" == sm90 ]]; then
  "$py" -m pip install --no-deps --target "$venv_path/restar-triton36" triton==3.6.0
fi
MAX_JOBS="${MAX_JOBS:-4}" "$py" -m pip install "flash-attn==$fa_version" --no-build-isolation
"${repo_root}/deploy/${arch}/run.sh" "$py" "${repo_root}/tools/check_kernels.py"
echo "Ready: source $venv_path/bin/activate"
