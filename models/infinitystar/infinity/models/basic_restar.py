# Copyright (c) 2025 FoundationVision
# SPDX-License-Identifier: MIT
"""InfinityStar inference with shared system optimizations, OSR and RIQ."""
import os
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None
from infinity.models.rope import apply_rotary_emb
from infinity.utils.sequence_parallel import sp_all_to_all, SequenceParallelManager as sp_manager


def _quantize_persistent_riq_kv(x, scale_ind, kind, layer_idx):
    from restar.riq.packed import GROUP, encode_layer, key_codebook

    heads = int(x.shape[1])
    return encode_layer(
        x, layer=int(layer_idx) if layer_idx is not None else 0, side=kind,
        tiers=[2] * heads, codebook=key_codebook(heads, x.device),
        n_vis=int(x.shape[2]) // GROUP * GROUP, iters=3,
        affine_dtype=torch.float16, scale_ind=scale_ind, store_pooled=False,
    )


def _maybe_compress_persistent_kv(scale_ind, k_cur, v_cur, layer_idx):
    # The 480p/10s preset compresses only reusable scale-27 history.
    if (os.environ.get('INFINITYSTAR_PERSISTENT_KV_ENABLE') != '1'
            or not isinstance(scale_ind, int) or scale_ind != 27
            or k_cur.shape[2] < 64):
        return k_cur, v_cur
    from restar.riq.packed import attach_route_metadata

    k_entry = _quantize_persistent_riq_kv(k_cur, scale_ind, 'k', layer_idx)
    v_entry = _quantize_persistent_riq_kv(v_cur, scale_ind, 'v', layer_idx)
    attach_route_metadata(k_entry, v_entry, k_cur, v_cur)
    return k_entry, v_entry


def _materialize_persistent_kv(x, dtype, device):
    from restar.riq.packed import PackedSide, decode_layer, key_codebook

    if not isinstance(x, PackedSide):
        return x.to(dtype) if dtype is not None and x.dtype != dtype else x
    out = decode_layer(x, codebook=key_codebook(x.shape[1], x.device), dtype=dtype or x.orig_dtype)
    return out.to(device) if device is not None and out.device != device else out


@torch.no_grad()
def _materialize_persistent_kv_pair(k_entry, v_entry, dtype, device):
    """Decode packed K/V together when both sides support the fused path."""
    from restar.riq.packed import PackedSide, key_codebook

    if (os.environ.get('INFINITYSTAR_RIQ_FUSED_DEQUANT', '1') == '1'
            and isinstance(k_entry, PackedSide) and isinstance(v_entry, PackedSide)):
        from restar.riq.fused_dequant import decode_pair
        needs_book = any(b['kind'].startswith('riq') for b in k_entry.buckets.values())
        book = key_codebook(k_entry.shape[1], k_entry.device) if needs_book else None
        out = decode_pair(k_entry, v_entry, codebook=book, dtype=dtype)
        if device is not None and out[0].device != device:
            return out[0].to(device), out[1].to(device)
        return out
    return (_materialize_persistent_kv(k_entry, dtype, device),
            _materialize_persistent_kv(v_entry, dtype, device))


@torch.no_grad()
def _materialize_kv_history(k_entries, v_entries, dtype, device):
    from restar.riq.packed import PackedSide

    if not any(isinstance(x, PackedSide) for entries in (k_entries, v_entries) for x in entries):
        return torch.cat(k_entries, dim=2), torch.cat(v_entries, dim=2)
    if len(k_entries) == len(v_entries) == 1:
        return _materialize_persistent_kv_pair(k_entries[0], v_entries[0], dtype, device)

    batch, heads, _, dim = k_entries[0].shape
    tokens = sum(int(x.shape[2]) for x in k_entries)
    k_hist = torch.empty((batch, heads, tokens, dim), device=device, dtype=dtype)
    v_hist = torch.empty_like(k_hist)
    offset = 0
    for k_entry, v_entry in zip(k_entries, v_entries):
        end = offset + int(k_entry.shape[2])
        k_tmp, v_tmp = _materialize_persistent_kv_pair(k_entry, v_entry, dtype, device)
        k_hist[:, :, offset:end].copy_(k_tmp)
        v_hist[:, :, offset:end].copy_(v_tmp)
        del k_tmp, v_tmp
        offset = end
    return k_hist, v_hist


try:
    from flash_attn.ops.rms_norm import rms_norm as rms_norm_impl
    from flash_attn.ops.fused_dense import fused_mlp_func
    flash_fused_op_installed = True
except ImportError:
    fused_mlp_func = None
    flash_fused_op_installed = False

    def rms_norm_impl(x, weight, epsilon):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).add_(epsilon)) * weight

def _try_fast_qk_rmsnorm(q, k, q_norm, k_norm) -> bool:
    if os.environ.get('INFINITYSTAR_FAST_QK_RMSNORM', '1') != '1':
        return False
    if not (q.is_cuda and k.is_cuda and q.is_contiguous() and k.is_contiguous()):
        return False
    if not (isinstance(q_norm, FastRMSNorm) and isinstance(k_norm, FastRMSNorm)):
        return False
    if not (q_norm.elementwise_affine and k_norm.elementwise_affine):
        return False
    try:
        from infinity.utils.fast_qk_kernels import apply_qk_rmsnorm_inplace
        return apply_qk_rmsnorm_inplace(q, k, q_norm.weight, k_norm.weight, q_norm.eps)
    except Exception:
        return False

def _try_exact_inplace_qk_rmsnorm(q, k, q_norm, k_norm) -> bool:
    """Reuse projection storage for the existing chunked RMSNorm path.

    Unlike ``INFINITYSTAR_FAST_QK_RMSNORM``, this does not change the norm
    implementation or its row chunking.  Q/K projection outputs are dead after
    normalization during inference, so writing the exact BF16 result back into
    those buffers removes the otherwise simultaneous projected+normalized
    full-sequence tensors.
    """
    if os.environ.get('INFINITYSTAR_QK_NORM_INPLACE', '0') != '1':
        return False
    if torch.is_grad_enabled() or not (q.is_contiguous() and k.is_contiguous()):
        return False
    if not (isinstance(q_norm, FastRMSNorm) and isinstance(k_norm, FastRMSNorm)):
        return False
    q_norm.forward_inplace(q)
    k_norm.forward_inplace(k)
    return True

def _try_exact_inplace_qk_rmsnorm_rope(q, k, q_norm, k_norm, rope_cache) -> bool:
    """Fuse the bit-exact normalization tail with RoPE when enabled."""
    if os.environ.get('INFINITYSTAR_EXACT_QK_ROPE_FUSION', '0') != '1':
        return False
    if os.environ.get('INFINITYSTAR_FAST_QK_RMSNORM', '1') == '1':
        return False
    if torch.is_grad_enabled() or not (q.is_contiguous() and k.is_contiguous()):
        return False
    if not (isinstance(q_norm, FastRMSNorm) and isinstance(k_norm, FastRMSNorm) and q_norm.elementwise_affine and k_norm.elementwise_affine):
        return False
    from infinity.utils.fast_qk_kernels import exact_qk_rmsnorm_rope_inplace
    return exact_qk_rmsnorm_rope_inplace(q, k, q_norm.weight, k_norm.weight, q_norm.eps, k_norm.eps, rope_cache)


class FastRMSNorm(nn.Module):

    def __init__(self, C, eps=1e-06, elementwise_affine=True):
        super().__init__()
        self.C = C
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(C))
        else:
            self.register_buffer('weight', torch.ones(C))

    def forward(self, x):
        src_type = x.dtype
        exact_finish = os.environ.get('INFINITYSTAR_EXACT_HIDDEN_RMSNORM_FUSION', '0') == '1' and self.C >= 1024 and (src_type == torch.bfloat16) and (not torch.is_grad_enabled()) and (not flash_fused_op_installed)

        def normalize(seg):
            if exact_finish:
                work = seg.float()
                inv_rms = torch.rsqrt(work.pow(2).mean(-1, keepdim=True).add_(self.eps))
                from infinity.utils.fast_qk_kernels import finish_exact_hidden_rmsnorm_bf16
                fused = finish_exact_hidden_rmsnorm_bf16(work, inv_rms, self.weight)
                if fused is not None:
                    return fused
            return rms_norm_impl(seg.float(), self.weight, epsilon=self.eps).to(src_type)
        chunk = int(os.environ.get('INFINITYSTAR_NORM_CHUNK_LEN', '16384'))
        if chunk > 0 and x.dim() >= 3 and (x.shape[1] > chunk) and (not torch.is_grad_enabled()):
            out = torch.empty_like(x)
            for s0 in range(0, x.shape[1], chunk):
                seg = x[:, s0:s0 + chunk]
                out[:, s0:s0 + chunk] = normalize(seg)
            return out
        return normalize(x)

    def forward_inplace(self, x):
        """Bit-equivalent inference RMSNorm that reuses ``x`` as destination."""
        if torch.is_grad_enabled():
            raise RuntimeError('FastRMSNorm.forward_inplace is inference-only')

        def normalize_into_(dst):
            work = dst.float()
            inv = torch.rsqrt(work.pow(2).mean(-1, keepdim=True).add_(self.eps))
            work.mul_(inv).mul_(self.weight)
            dst.copy_(work)
        chunk = int(os.environ.get('INFINITYSTAR_NORM_CHUNK_LEN', '16384'))
        if chunk > 0 and x.dim() >= 3 and (x.shape[1] > chunk):
            for s0 in range(0, x.shape[1], chunk):
                seg = x[:, s0:s0 + chunk]
                normalize_into_(seg)
            return x
        normalize_into_(x)
        return x

    def extra_repr(self) -> str:
        return f'C={self.C}, eps={self.eps:g}, elementwise_affine={self.elementwise_affine}'

def get_dropout_layer(p):
    return nn.Dropout(p, inplace=True) if p > 0 else nn.Identity()

class FFN(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0, fused_mlp=False):
        super().__init__()
        self.fused_mlp_func = fused_mlp_func if fused_mlp else None
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU(approximate='tanh')
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = get_dropout_layer(drop)
        self.heuristic = -1

    def forward(self, x):
        if self.fused_mlp_func is not None:
            return self.drop(self.fused_mlp_func(x=x, weight1=self.fc1.weight, weight2=self.fc2.weight, bias1=self.fc1.bias, bias2=self.fc2.bias, activation='gelu_approx', save_pre_act=self.training, return_residual=False, checkpoint_lvl=0, heuristic=self.heuristic, process_group=None))
        return self.drop(self.fc2(self.act(self.fc1(x))))

    def extra_repr(self) -> str:
        return f'fused_mlp={self.fused_mlp_func is not None}'
_FFN_FP8_CACHE = {'env_snapshot': None, 'cfg': None}
_FP8_E4M3_MAX = 448.0

def _load_ffn_fp8_cfg():
    enable_str = os.environ.get('INFINITYSTAR_FFN_FP8_ENABLE', '')
    min_lcur_str = os.environ.get('INFINITYSTAR_FFN_FP8_MIN_LCUR', '50000')
    backend_str = os.environ.get('INFINITYSTAR_FFN_FP8_BACKEND', 'te').strip().lower()
    include_down_str = os.environ.get('INFINITYSTAR_FFN_FP8_INCLUDE_DOWN', '0')
    free_original_str = os.environ.get('INFINITYSTAR_FFN_FP8_FREE_ORIGINAL', '0')
    enable_from_scale_str = os.environ.get('INFINITYSTAR_FFN_FP8_ENABLE_FROM_SCALE', '')
    disable_from_scale_str = os.environ.get('INFINITYSTAR_FFN_FP8_DISABLE_FROM_SCALE', '')
    scale_set_str = os.environ.get('INFINITYSTAR_FFN_FP8_SCALE_SET', '')
    dense_layers_str = os.environ.get('INFINITYSTAR_FFN_FP8_DENSE_LAYERS', '')
    e4m3_layers_str = os.environ.get('INFINITYSTAR_FFN_E4M3_LAYERS', '')
    snapshot = (enable_str, min_lcur_str, backend_str, include_down_str, free_original_str, enable_from_scale_str, disable_from_scale_str, scale_set_str, dense_layers_str, e4m3_layers_str)
    if _FFN_FP8_CACHE['env_snapshot'] == snapshot:
        return _FFN_FP8_CACHE['cfg']
    cfg = None
    if enable_str.strip() == '1':
        try:
            min_lcur = int(min_lcur_str)
        except ValueError:
            min_lcur = 50000
        backend = backend_str if backend_str in ('te', 'te_block', 'te_nvfp4', 'manual', 'manual_fused') else 'te'
        include_down = include_down_str.strip() == '1'
        free_original = free_original_str.strip() == '1'
        enable_from_scale = None
        if enable_from_scale_str.strip():
            try:
                enable_from_scale = int(enable_from_scale_str)
            except ValueError:
                enable_from_scale = None
        disable_from_scale = None
        if disable_from_scale_str.strip():
            try:
                disable_from_scale = int(disable_from_scale_str)
            except ValueError:
                disable_from_scale = None
        scale_set = set()
        for part in scale_set_str.replace(';', ',').split(','):
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                (lo, hi) = (int(x.strip()) for x in part.split('-', 1))
                if hi < lo:
                    (lo, hi) = (hi, lo)
                scale_set.update(range(lo, hi + 1))
            else:
                scale_set.add(int(part))
        dense_layers = set()
        for part in dense_layers_str.replace(';', ',').split(','):
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                (lo, hi) = (int(x.strip()) for x in part.split('-', 1))
                if hi < lo:
                    (lo, hi) = (hi, lo)
                dense_layers.update(range(lo, hi + 1))
            else:
                dense_layers.add(int(part))
        e4m3_layers = set()
        for part in e4m3_layers_str.replace(';', ',').split(','):
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                (lo, hi) = (int(x.strip()) for x in part.split('-', 1))
                if hi < lo:
                    (lo, hi) = (hi, lo)
                e4m3_layers.update(range(lo, hi + 1))
            else:
                e4m3_layers.add(int(part))
        cfg = {'min_lcur': min_lcur, 'backend': backend, 'include_down': include_down, 'free_original': free_original, 'enable_from_scale': enable_from_scale, 'disable_from_scale': disable_from_scale, 'scale_set': frozenset(scale_set), 'dense_layers': frozenset(dense_layers), 'e4m3_layers': frozenset(e4m3_layers)}
    _FFN_FP8_CACHE['env_snapshot'] = snapshot
    _FFN_FP8_CACHE['cfg'] = cfg
    if cfg is not None:
        print(f"[ffn-fp8] ENABLED: backend={cfg['backend']}, min_lcur={cfg['min_lcur']}, include_down={cfg['include_down']}, free_original={cfg['free_original']}, enable_from_scale={cfg['enable_from_scale']}, disable_from_scale={cfg['disable_from_scale']}, scale_set={sorted(cfg['scale_set'])}, dense_layers={sorted(cfg['dense_layers'])}, e4m3_layers={sorted(cfg['e4m3_layers'])}")
    return cfg

@torch.no_grad()
def _fp8_quantize_weight(weight: torch.Tensor):
    """Pre-quantize a [out_features, in_features] weight to FP8 E4M3 with
    PER-OUTPUT-CHANNEL scaling. Real transformer FFN weights are heavily
    outlier-laden along input dimension; per-tensor amax would peg the scale
    to a few outlier columns and crush precision elsewhere. Per-output-channel
    isolates outliers to their own row, preserving bulk precision.

    Returns:
      w_fp8:   [out, in]  FP8 E4M3 (contiguous, row-major)
      w_scale: [out]      fp32 (per output channel)
    """
    amax_per_out = weight.abs().amax(dim=-1, keepdim=True).clamp_min(1e-06).float()
    scale_per_out = amax_per_out / _FP8_E4M3_MAX
    w_scaled = weight.float() / scale_per_out
    w_fp8 = w_scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return (w_fp8.contiguous(), scale_per_out.squeeze(-1).contiguous())


def _fp8_cat_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """torch.cat is not implemented for FP8 tensors in this stack."""
    out = torch.empty((a.shape[0] + b.shape[0], a.shape[1]), device=a.device, dtype=a.dtype)
    out[:a.shape[0]].copy_(a)
    out[a.shape[0]:].copy_(b)
    return out

def _fp8_transpose_weight(w_fp8: torch.Tensor) -> torch.Tensor:
    """Return the KxN FP8 weight view expected by torch._scaled_mm.

    _scaled_mm wants b.stride(0) == 1. A plain .t() view of the [N, K]
    FP8 weight has that layout; making it contiguous breaks the contract.
    """
    return w_fp8.t()
if triton is not None:

    @triton.jit
    def _fp8_swiglu_amax_kernel(gate_up_ptr, partial_ptr, M: tl.constexpr, N: tl.constexpr, NB: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        base = rows[:, None] * (2 * N) + cols[None, :]
        gate = tl.load(gate_up_ptr + base, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + base + N, mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        inner_abs = tl.abs(gate * sig * up)
        inner_abs = tl.where(mask, inner_abs, 0.0)
        amax = tl.max(inner_abs, axis=1)
        tl.store(partial_ptr + rows * NB + pid_n, amax, mask=rows < M)

    @triton.jit
    def _fp8_swiglu_scale_kernel(partial_ptr, scale_ptr, M: tl.constexpr, M_PAD: tl.constexpr, NB: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_NB: tl.constexpr):
        pid_m = tl.program_id(0)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs = tl.arange(0, BLOCK_NB)
        mask = (rows[:, None] < M) & (offs[None, :] < NB)
        vals = tl.load(partial_ptr + rows[:, None] * NB + offs[None, :], mask=mask, other=0.0)
        amax = tl.max(vals, axis=1)
        scale = tl.maximum(amax / 448.0, 1e-06)
        scale = tl.where(rows < M, scale, 1.0)
        tl.store(scale_ptr + rows, scale, mask=rows < M_PAD)

    @triton.jit
    def _fp8_swiglu_quant_kernel(gate_up_ptr, scale_ptr, out_ptr, M, M_PAD, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        load_mask = (rows[:, None] < M) & (cols[None, :] < N)
        store_mask = (rows[:, None] < M_PAD) & (cols[None, :] < N)
        base = rows[:, None] * (2 * N) + cols[None, :]
        gate = tl.load(gate_up_ptr + base, mask=load_mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + base + N, mask=load_mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        inner = gate * sig * up
        scale = tl.load(scale_ptr + rows, mask=rows < M_PAD, other=1.0).to(tl.float32)
        q = inner / scale[:, None]
        q = tl.maximum(tl.minimum(q, 448.0), -448.0)
        q = tl.where(load_mask, q, 0.0)
        tl.store(out_ptr + rows[:, None] * N + cols[None, :], q, mask=store_mask)

    @triton.jit
    def _fp8_swiglu_quant_single_kernel(gate_up_ptr, scale_ptr, out_ptr, M, M_PAD, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_m = tl.program_id(0)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        load_mask = (rows[:, None] < M) & (cols[None, :] < N)
        store_mask = (rows[:, None] < M_PAD) & (cols[None, :] < N)
        base = rows[:, None] * (2 * N) + cols[None, :]
        gate = tl.load(gate_up_ptr + base, mask=load_mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + base + N, mask=load_mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        inner = gate * sig * up
        inner = tl.where(load_mask, inner, 0.0)
        amax = tl.max(tl.abs(inner), axis=1)
        scale = tl.maximum(amax / 448.0, 1e-06)
        scale = tl.where(rows < M, scale, 1.0)
        q = inner / scale[:, None]
        q = tl.maximum(tl.minimum(q, 448.0), -448.0)
        q = tl.where(load_mask, q, 0.0)
        tl.store(scale_ptr + rows, scale, mask=rows < M_PAD)
        tl.store(out_ptr + rows[:, None] * N + cols[None, :], q, mask=store_mask)
else:
    _fp8_swiglu_amax_kernel = None
    _fp8_swiglu_scale_kernel = None
    _fp8_swiglu_quant_kernel = None
    _fp8_swiglu_quant_single_kernel = None

@torch.no_grad()
def _fp8_swiglu_quant_to_fp8(gate_up: torch.Tensor, hidden_features: int):
    """Fuse SwiGLU and activation quantization for FP8 down projection.

    Input is the BF16 output of the fused gate/up GEMM, shape [..., 2 * hidden].
    Output is an FP8 [M_pad, hidden] matrix plus row-wise [M_pad, 1] scales,
    ready to feed directly into torch._scaled_mm for down_proj.
    """
    if triton is None or _fp8_swiglu_amax_kernel is None or (not gate_up.is_cuda):
        return None
    if gate_up.shape[-1] != 2 * hidden_features:
        return None
    gate_up_2d = gate_up.reshape(-1, 2 * hidden_features).contiguous()
    M = gate_up_2d.shape[0]
    if M == 0:
        return None
    N = hidden_features
    M_pad = (M + 15) // 16 * 16
    block_m = int(os.environ.get('INFINITYSTAR_FFN_FP8_SWIGLU_BLOCK_M', '8'))
    block_n = int(os.environ.get('INFINITYSTAR_FFN_FP8_SWIGLU_BLOCK_N', '512'))
    n_col_blocks = triton.cdiv(N, block_n)
    block_nb = triton.next_power_of_2(n_col_blocks)
    scale = torch.empty((M_pad, 1), device=gate_up.device, dtype=torch.float32)
    out_fp8 = torch.empty((M_pad, N), device=gate_up.device, dtype=torch.float8_e4m3fn)
    use_single = os.environ.get('INFINITYSTAR_FFN_FP8_SWIGLU_SINGLE_PASS', '1') == '1'
    if use_single and _fp8_swiglu_quant_single_kernel is not None and (N <= 16384):
        full_block_n = triton.next_power_of_2(N)
        full_block_m = 2 if N >= 16384 else 4 if N >= 8192 else 8
        _fp8_swiglu_quant_single_kernel[triton.cdiv(M_pad, full_block_m),](gate_up_2d, scale, out_fp8, M=M, M_PAD=M_pad, N=N, BLOCK_M=full_block_m, BLOCK_N=full_block_n, num_warps=8)
        return (out_fp8, scale, M, (*gate_up.shape[:-1], N))
    partial = torch.empty((M, n_col_blocks), device=gate_up.device, dtype=torch.float32)
    grid_amax = (triton.cdiv(M, block_m), n_col_blocks)
    _fp8_swiglu_amax_kernel[grid_amax](gate_up_2d, partial, M=M, N=N, NB=n_col_blocks, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=8)
    _fp8_swiglu_scale_kernel[triton.cdiv(M_pad, 32),](partial, scale, M=M, M_PAD=M_pad, NB=n_col_blocks, BLOCK_M=32, BLOCK_NB=block_nb, num_warps=1)
    _fp8_swiglu_quant_kernel[grid_amax](gate_up_2d, scale, out_fp8, M=M, M_PAD=M_pad, N=N, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=8)
    return (out_fp8, scale, M, (*gate_up.shape[:-1], N))

@torch.no_grad()
def _fp8_scaled_mm_from_quantized(x_fp8: torch.Tensor, x_scale: torch.Tensor, M: int, out_shape, w_t_fp8: torch.Tensor, w_scale: torch.Tensor):
    out_features = w_scale.numel()
    out_2d = torch._scaled_mm(x_fp8, w_t_fp8, scale_a=x_scale, scale_b=w_scale.float().view(1, out_features), out_dtype=torch.bfloat16)
    if out_2d.shape[0] != M:
        out_2d = out_2d[:M]
    return out_2d.view(*out_shape[:-1], out_features)

@torch.no_grad()
def _fp8_scaled_linear(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, w_t_fp8: Optional[torch.Tensor]=None):
    """y = x @ w.T using torch._scaled_mm with true row-wise scales.

    x is quantized per token row: scale_a [M, 1].
    weight is pre-quantized per output channel: scale_b [1, N].
    Passing both scales into _scaled_mm avoids the previous full output
    broadcast multiply, which was expensive for FFN-sized matrices.
    """
    orig_shape = x.shape
    in_features = x.shape[-1]
    out_features = w_scale.numel()
    x_2d = x.reshape(-1, in_features).contiguous()
    M = x_2d.shape[0]
    x_scale = x_2d.abs().amax(dim=-1, keepdim=True).clamp_min(1e-06).float() / _FP8_E4M3_MAX
    x_fp8 = (x_2d / x_scale.to(x_2d.dtype)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    pad = (16 - M % 16) % 16
    if pad > 0:
        x_fp8 = torch.cat([x_fp8, torch.zeros(pad, in_features, device=x.device, dtype=torch.float8_e4m3fn)], dim=0)
        x_scale = torch.cat([x_scale, torch.ones(pad, 1, device=x.device, dtype=torch.float32)], dim=0)
    mat2 = w_t_fp8 if w_t_fp8 is not None else w_fp8.t()
    out_2d = torch._scaled_mm(x_fp8, mat2, scale_a=x_scale, scale_b=w_scale.float().view(1, out_features), out_dtype=torch.bfloat16)
    if pad > 0:
        out_2d = out_2d[:M]
    return out_2d.view(*orig_shape[:-1], out_features)

@torch.no_grad()
def _fp8_dequant_to_bf16(w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Reconstruct a BF16 weight from its FP8 form with per-output-channel scales.
    w_fp8: [out, in]   FP8
    w_scale: [out]     fp32
    Returns: [out, in] BF16
    """
    return (w_fp8.float() * w_scale.unsqueeze(-1)).to(torch.bfloat16)

def _ffn_effective_M(x: torch.Tensor) -> int:
    """Product of all dims except last (= total token rows fed to GEMM)."""
    M = 1
    for d in x.shape[:-1]:
        M *= d
    return M

def _ffn_scale_to_int(scale_ind):
    if scale_ind is None:
        return None
    try:
        return int(scale_ind)
    except (TypeError, ValueError):
        return None

def _ffn_chunk_len() -> int:
    try:
        return int(os.environ.get('INFINITYSTAR_FFN_CHUNK_LEN', '8192'))
    except ValueError:
        return 0

def _ffn_fp8_chunk_len() -> int:
    """Token chunk for the TE FP8 FFN. Defaults to the BF16 FFN chunk so FP8 does
    not silently bypass it; INFINITYSTAR_FFN_FP8_CHUNK_LEN overrides for sweeps
    (0 disables chunking)."""
    v = os.environ.get('INFINITYSTAR_FFN_FP8_CHUNK_LEN')
    if v is None:
        return _ffn_chunk_len()
    try:
        return int(v)
    except ValueError:
        return _ffn_chunk_len()

class Qwen3MLP(nn.Module):

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()
        object.__setattr__(self, '_fp8_inited', False)
        object.__setattr__(self, '_fp8_gate_w', None)
        object.__setattr__(self, '_fp8_gate_s', None)
        object.__setattr__(self, '_fp8_up_w', None)
        object.__setattr__(self, '_fp8_up_s', None)
        object.__setattr__(self, '_fp8_gate_up_w', None)
        object.__setattr__(self, '_fp8_gate_up_w_t', None)
        object.__setattr__(self, '_fp8_gate_up_s', None)
        object.__setattr__(self, '_fp8_down_w', None)
        object.__setattr__(self, '_fp8_down_w_t', None)
        object.__setattr__(self, '_fp8_down_s', None)
        object.__setattr__(self, '_te_inited', False)
        object.__setattr__(self, '_te_include_down', False)
        object.__setattr__(self, '_te_gate', None)
        object.__setattr__(self, '_te_up', None)
        object.__setattr__(self, '_te_down', None)
        object.__setattr__(self, '_te_recipe', None)
        object.__setattr__(self, '_te_backend', None)
        object.__setattr__(self, '_ffn_layer_index', None)

    @torch.no_grad()
    def _fp8_init(self, include_down: bool, free_original: bool=False):
        """Pre-quantize gate/up (and optionally down) weights to FP8.

        Keep the original BF16 weights by default so small scales can take the
        exact baseline path. Freeing is still available as an explicit memory
        tradeoff, but it makes sub-threshold calls fall back to dequantized
        weights and is not the recommended benchmarking mode.
        """
        if not self._fp8_inited:
            device = self.gate_proj.weight.device
            src_dtype = self.gate_proj.weight.dtype
            (w_g, s_g) = _fp8_quantize_weight(self.gate_proj.weight.data)
            (w_u, s_u) = _fp8_quantize_weight(self.up_proj.weight.data)
            object.__setattr__(self, '_fp8_gate_w', w_g)
            object.__setattr__(self, '_fp8_gate_s', s_g)
            object.__setattr__(self, '_fp8_up_w', w_u)
            object.__setattr__(self, '_fp8_up_s', s_u)
            gate_up_w = _fp8_cat_rows(w_g, w_u)
            object.__setattr__(self, '_fp8_gate_up_w', gate_up_w)
            object.__setattr__(self, '_fp8_gate_up_w_t', _fp8_transpose_weight(gate_up_w))
            object.__setattr__(self, '_fp8_gate_up_s', torch.cat((s_g, s_u), dim=0).contiguous())
            object.__setattr__(self, '_fp8_inited', True)
            if free_original:
                self.gate_proj.weight.data = torch.empty(0, device=device, dtype=src_dtype)
                self.up_proj.weight.data = torch.empty(0, device=device, dtype=src_dtype)
                torch.cuda.empty_cache()
        if include_down and self._fp8_down_w is None:
            device = self.down_proj.weight.device
            src_dtype = self.down_proj.weight.dtype
            (w_d, s_d) = _fp8_quantize_weight(self.down_proj.weight.data)
            object.__setattr__(self, '_fp8_down_w', w_d)
            object.__setattr__(self, '_fp8_down_w_t', _fp8_transpose_weight(w_d))
            object.__setattr__(self, '_fp8_down_s', s_d)
            if free_original:
                self.down_proj.weight.data = torch.empty(0, device=device, dtype=src_dtype)
                torch.cuda.empty_cache()

    def _bf16_forward(self, x):
        chunk = _ffn_chunk_len()
        if chunk > 0 and x.dim() == 3 and (x.shape[1] > chunk) and (not self.training):
            out = torch.empty_like(x)
            for s in range(0, x.shape[1], chunk):
                e = min(s + chunk, x.shape[1])
                out[:, s:e].copy_(self._bf16_forward_whole(x[:, s:e]))
            return out
        return self._bf16_forward_whole(x)

    def _bf16_forward_whole(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    def _dequant_forward(self, x, include_down: bool):
        w_g = _fp8_dequant_to_bf16(self._fp8_gate_w, self._fp8_gate_s)
        w_u = _fp8_dequant_to_bf16(self._fp8_up_w, self._fp8_up_s)
        gate = F.linear(x, w_g)
        up = F.linear(x, w_u)
        inner = self.act_fn(gate) * up
        if include_down:
            w_d = _fp8_dequant_to_bf16(self._fp8_down_w, self._fp8_down_s)
            return F.linear(inner, w_d)
        return self.down_proj(inner)

    @torch.no_grad()
    def _te_init(self, include_down: bool, free_original: bool=False, backend: str='te'):
        if self._te_inited and (not include_down or self._te_include_down):
            if free_original:
                device = self.gate_proj.weight.device
                dtype = self.gate_proj.weight.dtype
                if self.gate_proj.weight.numel() or self.up_proj.weight.numel():
                    self.gate_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
                    self.up_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
                if include_down and self._te_include_down and self.down_proj.weight.numel():
                    self.down_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
            return True
        try:
            import transformer_engine.pytorch as te
            from transformer_engine.common.recipe import DelayedScaling, Float8CurrentScaling, Format
            if backend == 'te_block':
                from transformer_engine.common.recipe import Float8BlockScaling
            if backend == 'te_nvfp4':
                from transformer_engine.common.recipe import NVFP4BlockScaling
        except Exception as exc:
            if os.environ.get('INFINITYSTAR_FFN_FP8_STRICT', '0') == '1':
                raise RuntimeError(f'TransformerEngine backend={backend!r} was requested but could not be initialized; refusing the slower implicit manual FP8 fallback') from exc
            return False
        device = self.gate_proj.weight.device
        dtype = self.gate_proj.weight.dtype
        if backend == 'te_block':
            import ctypes
            runtime = ctypes.CDLL('libcudart.so.12')
            runtime_version = ctypes.c_int()
            status = runtime.cudaRuntimeGetVersion(ctypes.byref(runtime_version))
            capability = torch.cuda.get_device_capability(device)
            if status != 0 or runtime_version.value < 12090 or capability != (9, 0):
                raise RuntimeError(f'te_block requires an SM90 GPU and a preloaded CUDA >=12.9 runtime; got status={status}, runtime={runtime_version.value}, capability={capability}')
            from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
            FP8GlobalStateManager.fp8_block_scaling_available = True
            FP8GlobalStateManager.reason_for_no_fp8_block_scaling = ''
        import contextlib
        import inspect
        if backend == 'te_nvfp4':
            row_scaled = os.environ.get('INFINITYSTAR_FFN_NVFP4_ROW_SCALED', '0') == '1'
            recipe = NVFP4BlockScaling(row_scaled_activation=row_scaled, disable_rht=row_scaled)
        elif backend == 'te_block':
            recipe = Float8BlockScaling(use_f32_scales=os.environ.get('INFINITYSTAR_FFN_FP8_BLOCK_F32_SCALES', '1') == '1', fp8_format=Format.E4M3, x_block_scaling_dim=1, w_block_scaling_dim=2)
        else:
            fp8_scaling = os.environ.get('INFINITYSTAR_FFN_FP8_SCALING', 'current').strip().lower()
            if fp8_scaling == 'delayed':
                recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=1, amax_compute_algo='most_recent')
            else:
                recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
        use_model_init = backend in ('te', 'te_block', 'te_nvfp4') and os.environ.get('INFINITYSTAR_FFN_FP8_MODEL_INIT', '0') == '1'
        _fp8_ctx = lambda : contextlib.nullcontext()
        if use_model_init:
            try:
                takes_recipe = 'recipe' in inspect.signature(te.fp8_model_init).parameters
            except (TypeError, ValueError):
                takes_recipe = False
            try:
                if takes_recipe:
                    with te.fp8_model_init(enabled=True, recipe=recipe):
                        pass
                    _fp8_ctx = lambda : te.fp8_model_init(enabled=True, recipe=recipe)
                else:
                    with te.fp8_model_init(enabled=True):
                        pass
                    _fp8_ctx = lambda : te.fp8_model_init(enabled=True)
            except Exception:
                pass

        def _mk_linear(in_f, out_f, src):
            with _fp8_ctx():
                lin = te.Linear(in_f, out_f, bias=False, params_dtype=dtype, device=device).eval()
            with torch.no_grad():
                lin.weight.copy_(src)
            return lin
        if not self._te_inited:
            self._te_gate = _mk_linear(self.hidden_size, self.intermediate_size, self.gate_proj.weight)
            self._te_up = _mk_linear(self.hidden_size, self.intermediate_size, self.up_proj.weight)
            self._te_recipe = recipe
            self._te_backend = backend
            object.__setattr__(self, '_te_inited', True)
            if free_original:
                self.gate_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
                self.up_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
                torch.cuda.empty_cache()
        if include_down and (not self._te_include_down):
            self._te_down = _mk_linear(self.intermediate_size, self.hidden_size, self.down_proj.weight)
            object.__setattr__(self, '_te_include_down', True)
            if free_original:
                self.down_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
                torch.cuda.empty_cache()
        return True

    def _te_bf16_forward(self, x, include_down: bool):
        inner = self.act_fn(self._te_gate(x)) * self._te_up(x)
        if include_down and self._te_down is not None:
            return self._te_down(inner)
        return self.down_proj(inner)

    def _te_fp8_forward(self, x, include_down: bool):
        m = _ffn_effective_M(x)
        pad_m = -m % 16
        if pad_m:
            x2 = x.reshape(m, x.shape[-1])
            padded = torch.zeros((m + pad_m, x.shape[-1]), device=x.device, dtype=x.dtype)
            padded[:m].copy_(x2)
            out = self._te_fp8_forward(padded, include_down)[:m]
            return out.reshape(*x.shape[:-1], self.hidden_size)
        import transformer_engine.pytorch as te
        if include_down:
            with te.fp8_autocast(enabled=True, fp8_recipe=self._te_recipe):
                return self._te_down(self.act_fn(self._te_gate(x)) * self._te_up(x))
        with te.fp8_autocast(enabled=True, fp8_recipe=self._te_recipe):
            inner = self.act_fn(self._te_gate(x)) * self._te_up(x)
        return self.down_proj(inner)

    def _te_fp8_forward_chunked(self, x, include_down: bool):
        """FP8 FFN over the sequence in token chunks, preallocating the full
        output and writing each chunk in place.

        Without this the TE path processes the whole 72k-token sequence at once and
        its [M, 16384] gate/up intermediate (the FFN's largest transient) is never
        chunked -- it silently bypassed the BF16 path's INFINITYSTAR_FFN_CHUNK_LEN
        and became the 720p/10s AR peak. A ``torch.cat`` of per-chunk outputs would
        hold every chunk output plus the final tensor at once; ``out.empty_like +
        copy_`` keeps only one chunk's transient live. FFN is token-independent, so
        this is exact per row (the only change is that TE computes activation amax
        per chunk instead of per sequence, within the FP8 approximation already in
        use).
        """
        chunk = _ffn_fp8_chunk_len()
        if chunk <= 0 or x.dim() != 3 or x.shape[1] <= chunk or self.training:
            return self._te_fp8_forward(x, include_down)
        out = torch.empty_like(x)
        for s in range(0, x.shape[1], chunk):
            e = min(s + chunk, x.shape[1])
            out[:, s:e].copy_(self._te_fp8_forward(x[:, s:e], include_down))
        return out

    def _ffn_fallback(self, x, cfg):
        if self.gate_proj.weight.numel() > 0 and self.up_proj.weight.numel() > 0:
            return self._bf16_forward(x)
        if self._te_inited:
            if self._te_backend in ('te_block', 'te_nvfp4'):
                return self._te_fp8_forward_chunked(x, cfg['include_down'])
            return self._te_bf16_forward(x, cfg['include_down'])
        return self._dequant_forward(x, cfg['include_down'])

    def forward(self, x, scale_ind: int=None):
        cfg = _load_ffn_fp8_cfg()
        if cfg is None:
            return self._bf16_forward(x)
        if self._ffn_layer_index in cfg.get('dense_layers', ()):
            return self._bf16_forward(x)
        scale_int = _ffn_scale_to_int(scale_ind)
        scale_set = cfg.get('scale_set', ())
        if scale_set and (scale_int is None or scale_int not in scale_set):
            return self._ffn_fallback(x, cfg)
        enable_from_scale = cfg.get('enable_from_scale')
        if enable_from_scale is not None and (scale_int is None or scale_int < enable_from_scale):
            return self._ffn_fallback(x, cfg)
        M = _ffn_effective_M(x)
        if M < cfg['min_lcur']:
            return self._ffn_fallback(x, cfg)
        disable_from_scale = cfg.get('disable_from_scale')
        if disable_from_scale is not None and scale_int is not None and (scale_int >= disable_from_scale):
            return self._ffn_fallback(x, cfg)
        backend = 'te' if self._ffn_layer_index in cfg.get('e4m3_layers', ()) else cfg.get('backend', 'te')
        release_from = os.environ.get('INFINITYSTAR_FFN_FP8_RELEASE_FROM_SCALE', '')
        free_original = cfg.get('free_original', False) and (not release_from or (scale_int is not None and scale_int >= int(release_from)))
        if free_original and self._ffn_layer_index == 0 and (backend in ('te', 'te_block', 'te_nvfp4')):
            _release_all_ffn_bf16_originals(include_down=cfg['include_down'])
        if backend in ('te', 'te_block', 'te_nvfp4') and self._te_init(cfg['include_down'], free_original, backend):
            return self._te_fp8_forward_chunked(x, cfg['include_down'])
        self._fp8_init(cfg['include_down'], free_original)
        gate_up = _fp8_scaled_linear(x, self._fp8_gate_up_w, self._fp8_gate_up_s, self._fp8_gate_up_w_t)
        if cfg['include_down'] and cfg.get('backend') == 'manual_fused':
            quant = _fp8_swiglu_quant_to_fp8(gate_up, self.intermediate_size)
            if quant is not None:
                (inner_fp8, inner_scale, inner_M, inner_shape) = quant
                return _fp8_scaled_mm_from_quantized(inner_fp8, inner_scale, inner_M, inner_shape, self._fp8_down_w_t, self._fp8_down_s)
        (gate, up) = gate_up.split(self.intermediate_size, dim=-1)
        inner = self.act_fn(gate) * up
        if cfg['include_down']:
            return _fp8_scaled_linear(inner, self._fp8_down_w, self._fp8_down_s, self._fp8_down_w_t)
        return self.down_proj(inner)
_FFN_RELEASE_MODULES = ()
_FFN_RELEASE_DONE = False

@torch.no_grad()
def _release_all_ffn_bf16_originals(*, include_down: bool) -> int:
    """Drop exact FFN weights only after the configured tail scale is reached."""
    global _FFN_RELEASE_DONE
    if _FFN_RELEASE_DONE:
        return 0
    released = 0
    for mod in _FFN_RELEASE_MODULES:
        if not getattr(mod, '_te_inited', False):
            continue
        device = mod.gate_proj.weight.device
        dtype = mod.gate_proj.weight.dtype
        if mod.gate_proj.weight.numel() or mod.up_proj.weight.numel():
            mod.gate_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
            mod.up_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
            released += 2
        if include_down and getattr(mod, '_te_include_down', False) and mod.down_proj.weight.numel():
            mod.down_proj.weight.data = torch.empty(0, device=device, dtype=dtype)
            released += 1
    _FFN_RELEASE_DONE = True
    return released

@torch.no_grad()
def reset_ffn_native_quant_after_warmup(model) -> int:
    """Drop warmup-only TE weights while retaining the exact BF16 source.

    Tail-only quantization cannot keep both copies across the measured rollout:
    the first 72k-token (pre-tail) BF16 scale otherwise reaches its activation
    peak while every layer still owns a native NVFP4 duplicate.  Warmup has
    already compiled the kernels, so discard only the native weight modules and
    recreate them lazily when the quantized tail is first reached.  Each layer's
    ``_te_init(..., free_original=True)`` then atomically replaces its BF16
    source with the compact native weight.
    """
    global _FFN_RELEASE_DONE
    reset = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen3MLP) or not getattr(mod, '_te_inited', False):
            continue
        mod._te_gate = None
        mod._te_up = None
        mod._te_down = None
        object.__setattr__(mod, '_te_recipe', None)
        object.__setattr__(mod, '_te_backend', None)
        object.__setattr__(mod, '_te_inited', False)
        object.__setattr__(mod, '_te_include_down', False)
        reset += 1
    _FFN_RELEASE_DONE = False
    if reset and torch.cuda.is_available():
        import gc
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return reset

def prepare_ffn_fp8_for_inference(model) -> int:
    """Prepare env-gated FFN FP8 modules before timed inference.

    This is intentionally separate from model construction: call it after weights
    are loaded and after setting INFINITYSTAR_FFN_FP8_* env vars. It avoids
    counting TE module construction in the largest scale.
    """
    cfg = _load_ffn_fp8_cfg()
    global _FFN_RELEASE_MODULES, _FFN_RELEASE_DONE
    ffn_modules = [mod for mod in model.modules() if isinstance(mod, Qwen3MLP)]
    _FFN_RELEASE_MODULES = tuple(ffn_modules)
    _FFN_RELEASE_DONE = False
    for (layer_index, mod) in enumerate(ffn_modules):
        object.__setattr__(mod, '_ffn_layer_index', layer_index)
    if cfg is not None and cfg.get('backend') in ('te', 'te_block', 'te_nvfp4') and (os.environ.get('INFINITYSTAR_FFN_FP8_MODEL_INIT', '0') == '1') and (os.environ.get('INFINITYSTAR_FFN_NVFP4_LAZY_NATIVE', '1') == '1') and (cfg.get('backend') in ('te_block', 'te_nvfp4') or cfg.get('enable_from_scale') is not None):
        return 0
    if cfg is None:
        return 0
    prepared = 0
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, Qwen3MLP) and mod._ffn_layer_index in cfg.get('dense_layers', ()):
                continue
            backend = 'te' if getattr(mod, '_ffn_layer_index', None) in cfg.get('e4m3_layers', ()) else cfg.get('backend', 'te')
            if backend in ('te', 'te_block', 'te_nvfp4') and hasattr(mod, '_te_init'):
                if mod._te_init(cfg['include_down'], cfg.get('free_original', False), backend):
                    prepared += 1
            elif cfg.get('backend') in ('manual', 'manual_fused') and hasattr(mod, '_fp8_init'):
                mod._fp8_init(cfg['include_down'], cfg.get('free_original', False))
                prepared += 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return prepared

class FFNSwiGLU(nn.Module):

    def __init__(self, in_features, hidden_features, out_features=None, drop=0.0, fused_mlp=False):
        super().__init__()
        self.fused_mlp_func = None
        hidden_features = round(2 * hidden_features / 3 / 256) * 256
        out_features = out_features or in_features
        self.hidden_features = hidden_features
        self.fcg = nn.Linear(in_features, hidden_features, bias=False)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=False)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=False)
        self.drop = get_dropout_layer(drop)
        object.__setattr__(self, '_fp8_inited', False)
        object.__setattr__(self, '_fp8_fcg_w', None)
        object.__setattr__(self, '_fp8_fcg_s', None)
        object.__setattr__(self, '_fp8_fc1_w', None)
        object.__setattr__(self, '_fp8_fc1_s', None)
        object.__setattr__(self, '_fp8_gate_up_w', None)
        object.__setattr__(self, '_fp8_gate_up_w_t', None)
        object.__setattr__(self, '_fp8_gate_up_s', None)
        object.__setattr__(self, '_fp8_fc2_w', None)
        object.__setattr__(self, '_fp8_fc2_w_t', None)
        object.__setattr__(self, '_fp8_fc2_s', None)

    @torch.no_grad()
    def _fp8_init(self, include_down: bool, free_original: bool=False):
        if not self._fp8_inited:
            device = self.fcg.weight.device
            src_dtype = self.fcg.weight.dtype
            (w_g, s_g) = _fp8_quantize_weight(self.fcg.weight.data)
            (w_1, s_1) = _fp8_quantize_weight(self.fc1.weight.data)
            object.__setattr__(self, '_fp8_fcg_w', w_g)
            object.__setattr__(self, '_fp8_fcg_s', s_g)
            object.__setattr__(self, '_fp8_fc1_w', w_1)
            object.__setattr__(self, '_fp8_fc1_s', s_1)
            gate_up_w = _fp8_cat_rows(w_g, w_1)
            object.__setattr__(self, '_fp8_gate_up_w', gate_up_w)
            object.__setattr__(self, '_fp8_gate_up_w_t', _fp8_transpose_weight(gate_up_w))
            object.__setattr__(self, '_fp8_gate_up_s', torch.cat((s_g, s_1), dim=0).contiguous())
            object.__setattr__(self, '_fp8_inited', True)
            if free_original:
                self.fcg.weight.data = torch.empty(0, device=device, dtype=src_dtype)
                self.fc1.weight.data = torch.empty(0, device=device, dtype=src_dtype)
                torch.cuda.empty_cache()
        if include_down and self._fp8_fc2_w is None:
            device = self.fc2.weight.device
            src_dtype = self.fc2.weight.dtype
            (w_2, s_2) = _fp8_quantize_weight(self.fc2.weight.data)
            object.__setattr__(self, '_fp8_fc2_w', w_2)
            object.__setattr__(self, '_fp8_fc2_w_t', _fp8_transpose_weight(w_2))
            object.__setattr__(self, '_fp8_fc2_s', s_2)
            if free_original:
                self.fc2.weight.data = torch.empty(0, device=device, dtype=src_dtype)
                torch.cuda.empty_cache()

    def _bf16_forward(self, x):
        return self.drop(self.fc2(F.silu(self.fcg(x), inplace=True).mul_(self.fc1(x))))

    def _dequant_forward(self, x, include_down: bool):
        w_g = _fp8_dequant_to_bf16(self._fp8_fcg_w, self._fp8_fcg_s)
        w_1 = _fp8_dequant_to_bf16(self._fp8_fc1_w, self._fp8_fc1_s)
        gate = F.linear(x, w_g)
        up = F.linear(x, w_1)
        inner = F.silu(gate) * up
        if include_down:
            w_2 = _fp8_dequant_to_bf16(self._fp8_fc2_w, self._fp8_fc2_s)
            return self.drop(F.linear(inner, w_2))
        return self.drop(self.fc2(inner))

    def forward(self, x, scale_ind: int=None):
        cfg = _load_ffn_fp8_cfg()
        if cfg is None:
            return self._bf16_forward(x)
        scale_int = _ffn_scale_to_int(scale_ind)
        scale_set = cfg.get('scale_set', ())
        if scale_set and (scale_int is None or scale_int not in scale_set):
            if self.fcg.weight.numel() > 0 and self.fc1.weight.numel() > 0:
                return self._bf16_forward(x)
            return self._dequant_forward(x, cfg['include_down'])
        enable_from_scale = cfg.get('enable_from_scale')
        if enable_from_scale is not None and (scale_int is None or scale_int < enable_from_scale):
            if self.fcg.weight.numel() > 0 and self.fc1.weight.numel() > 0:
                return self._bf16_forward(x)
            return self._dequant_forward(x, cfg['include_down'])
        M = _ffn_effective_M(x)
        if M < cfg['min_lcur']:
            if self.fcg.weight.numel() > 0 and self.fc1.weight.numel() > 0:
                return self._bf16_forward(x)
            return self._dequant_forward(x, cfg['include_down'])
        disable_from_scale = cfg.get('disable_from_scale')
        if disable_from_scale is not None and scale_int is not None and (scale_int >= disable_from_scale):
            if self.fcg.weight.numel() > 0 and self.fc1.weight.numel() > 0:
                return self._bf16_forward(x)
            return self._dequant_forward(x, cfg['include_down'])
        self._fp8_init(cfg['include_down'], cfg.get('free_original', False))
        gate_up = _fp8_scaled_linear(x, self._fp8_gate_up_w, self._fp8_gate_up_s, self._fp8_gate_up_w_t)
        if cfg['include_down'] and cfg.get('backend') == 'manual_fused':
            quant = _fp8_swiglu_quant_to_fp8(gate_up, self.hidden_features)
            if quant is not None:
                (inner_fp8, inner_scale, inner_M, inner_shape) = quant
                return self.drop(_fp8_scaled_mm_from_quantized(inner_fp8, inner_scale, inner_M, inner_shape, self._fp8_fc2_w_t, self._fp8_fc2_s))
        (gate, up) = gate_up.split(self.hidden_features, dim=-1)
        inner = F.silu(gate) * up
        if cfg['include_down']:
            return self.drop(_fp8_scaled_linear(inner, self._fp8_fc2_w, self._fp8_fc2_s, self._fp8_fc2_w_t))
        return self.drop(self.fc2(inner))

    def extra_repr(self) -> str:
        return f'fused_mlp={self.fused_mlp_func is not None}'

def _dense_gqa_native_enabled() -> bool:
    return os.environ.get('INFINITYSTAR_DENSE_GQA_NATIVE', '1') == '1'

def _load_restar_plan():
    """The offline ReSTAR OSR execution plan, or None when the env var is unset.

    A malformed or missing plan file raises: silently falling back to dense would
    make a measurement report speedups for a config that never ran.
    """
    if not os.environ.get('INFINITYSTAR_OSR_PLAN', '').strip():
        return None
    from restar.runtime import load_plan_from_env
    return load_plan_from_env()

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    (batch, num_key_value_heads, slen, head_dim) = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def _cleanup_cache(attn_module, scale_ind: int, context_info):
    """清理不再需要的历史 KV cache，避免显存泄漏。"""
    ref_scale_2_last_use = [-1] * len(context_info)
    for si in range(len(context_info)):
        for ref_si in context_info[si].get('ref_sids', []):
            ref_scale_2_last_use[ref_si] = si
    for ref_si in range(scale_ind):
        if ref_scale_2_last_use[ref_si] < scale_ind and attn_module.cached_k.get(ref_si) is not None:
            attn_module.cached_k[ref_si] = None
            attn_module.cached_v[ref_si] = None

class SelfAttention(nn.Module):

    def __init__(self, embed_dim=768, num_heads=12, num_key_value_heads=-1, use_flex_attn=False, pad_to_multiplier=1, rope2d_normalized_by_hw=0, mask_type='var', context_frames=1000000, steps_per_frame=4, arch='var', qwen_qkvo_bias=False):
        super().__init__()
        assert embed_dim % num_heads == 0
        assert num_key_value_heads == -1 or num_heads % num_key_value_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads > 0 else num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.arch = arch
        if self.arch == 'qwen':
            self.q_proj = nn.Linear(embed_dim, self.num_heads * self.head_dim, bias=qwen_qkvo_bias)
            self.k_proj = nn.Linear(embed_dim, self.num_key_value_heads * self.head_dim, bias=qwen_qkvo_bias)
            self.v_proj = nn.Linear(embed_dim, self.num_key_value_heads * self.head_dim, bias=qwen_qkvo_bias)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, embed_dim, bias=qwen_qkvo_bias)
            self.q_norm = FastRMSNorm(self.head_dim)
            self.k_norm = FastRMSNorm(self.head_dim)
        else:
            raise ValueError(f'arch {self.arch} not supported')
        self.caching = False
        self.cached_k = {}
        self.cached_v = {}
        self.use_flex_attn = use_flex_attn
        self.pad_to_multiplier = pad_to_multiplier
        self.rope2d_normalized_by_hw = rope2d_normalized_by_hw
        self.mask_type = mask_type
        self.context_frames = context_frames
        self.steps_per_frame = steps_per_frame

    def kv_caching(self, enable: bool):
        self.caching = enable
        self.cached_k = {}
        self.cached_v = {}

    def _fused_qkv_projection_enabled(self, hidden_states) -> bool:
        if os.environ.get('INFINITYSTAR_FUSED_QKV_PROJ', '0') != '1':
            return False
        if self.training or hidden_states.requires_grad:
            return False
        if self.q_proj.bias is not None or self.k_proj.bias is not None or self.v_proj.bias is not None:
            return False
        return hidden_states.is_cuda

    def _get_fused_qkv_weight(self):
        key = (self.q_proj.weight.data_ptr(), self.k_proj.weight.data_ptr(), self.v_proj.weight.data_ptr(), self.q_proj.weight.dtype, self.q_proj.weight.device)
        if getattr(self, '_fused_qkv_weight_key', None) != key:
            self._fused_qkv_weight = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0).contiguous()
            self._fused_qkv_weight_key = key
        return self._fused_qkv_weight

    def _project_qkv(self, hidden_states, view_shape):
        if self._fused_qkv_projection_enabled(hidden_states):
            q_dim = self.num_heads * self.head_dim
            kv_dim = self.num_key_value_heads * self.head_dim
            fused = F.linear(hidden_states, self._get_fused_qkv_weight())
            (q_flat, k_flat, v_flat) = fused.split((q_dim, kv_dim, kv_dim), dim=-1)
            if os.environ.get('INFINITYSTAR_FUSED_QKV_CONTIG', '1') == '1':
                q_flat = q_flat.contiguous()
                k_flat = k_flat.contiguous()
                v_flat = v_flat.contiguous()
            return (q_flat.view(view_shape), k_flat.view(view_shape), v_flat.view(view_shape), True)
        q_tmp = self.q_proj(hidden_states).view(view_shape)
        k_tmp = self.k_proj(hidden_states).view(view_shape)
        v_tmp = self.v_proj(hidden_states).view(view_shape)
        return (q_tmp, k_tmp, v_tmp, False)

    def forward(self, x, attn_bias_or_two_vector, attn_fn=None, rope2d_freqs_grid=[], scale_schedule=[], scale_ind=0, context_info=None, last_repetition_step=True, ref_text_scale_inds=[], keep_idx=None, block_idx: int=-1):
        """Apply the shared system engine with optional OSR attention and RIQ history."""
        if self.arch == 'qwen':
            hidden_states = x
            B = hidden_states.shape[0]
            C = hidden_states.shape[-1]
            if keep_idx is not None:
                sel_shape = (*hidden_states.shape[:-1], -1, self.head_dim)
                if self._fused_qkv_projection_enabled(hidden_states):
                    (q_tmp, k_tmp, v_tmp, _) = self._project_qkv(hidden_states, sel_shape)
                else:
                    q_tmp = self.q_proj(hidden_states).view(sel_shape)
                    k_tmp = self.k_proj(hidden_states).view(sel_shape)
                    v_tmp = self.v_proj(hidden_states).view(sel_shape)
                rope_sel = rope2d_freqs_grid[:, :, :, :, keep_idx, :]
                norm_rope_fused = not sp_manager.sp_on() and _try_exact_inplace_qk_rmsnorm_rope(q_tmp, k_tmp, self.q_norm, self.k_norm, rope_sel)
                if norm_rope_fused or _try_fast_qk_rmsnorm(q_tmp, k_tmp, self.q_norm, self.k_norm) or _try_exact_inplace_qk_rmsnorm(q_tmp, k_tmp, self.q_norm, self.k_norm):
                    q_cur = q_tmp.transpose(1, 2)
                    k_cur = k_tmp.transpose(1, 2)
                else:
                    q_cur = self.q_norm(q_tmp).transpose(1, 2)
                    k_cur = self.k_norm(k_tmp).transpose(1, 2)
                v_cur = v_tmp.transpose(1, 2)
                if not norm_rope_fused:
                    (q_cur, k_cur) = apply_rotary_emb(q_cur, k_cur, rope_sel)
            else:
                L = hidden_states.shape[1]
                hidden_shape = (*hidden_states.shape[:-1], -1, self.head_dim)
                if self._fused_qkv_projection_enabled(hidden_states):
                    (q_tmp, k_tmp, v_tmp, _) = self._project_qkv(hidden_states, hidden_shape)
                else:
                    q_tmp = self.q_proj(hidden_states).view(hidden_shape)
                    k_tmp = self.k_proj(hidden_states).view(hidden_shape)
                    v_tmp = self.v_proj(hidden_states).view(hidden_shape)
                norm_rope_fused = not sp_manager.sp_on() and _try_exact_inplace_qk_rmsnorm_rope(q_tmp, k_tmp, self.q_norm, self.k_norm, rope2d_freqs_grid)
                if norm_rope_fused or _try_fast_qk_rmsnorm(q_tmp, k_tmp, self.q_norm, self.k_norm) or _try_exact_inplace_qk_rmsnorm(q_tmp, k_tmp, self.q_norm, self.k_norm):
                    q_cur = q_tmp.transpose(1, 2)
                    k_cur = k_tmp.transpose(1, 2)
                else:
                    q_cur = self.q_norm(q_tmp).transpose(1, 2)
                    k_cur = self.k_norm(k_tmp).transpose(1, 2)
                v_cur = v_tmp.transpose(1, 2)
                if sp_manager.sp_on():
                    (sdim, gdim) = (1, 2)
                    L = L * sp_manager.get_sp_size()
                    C = C // sp_manager.get_sp_size()
                    q_cur = sp_all_to_all(q_cur, sdim, gdim)
                    k_cur = sp_all_to_all(k_cur, sdim, gdim)
                    v_cur = sp_all_to_all(v_cur, sdim, gdim)
                if not norm_rope_fused:
                    (q_cur, k_cur) = apply_rotary_emb(q_cur, k_cur, rope2d_freqs_grid)
            if self.caching and last_repetition_step:
                # Only build a cache entry if another scale reads this KV.
                if context_info is None or not isinstance(scale_ind, int):
                    cache_is_needed = True
                else:
                    infos = context_info.values() if isinstance(context_info, dict) else context_info
                    cache_is_needed = any(scale_ind in info.get('ref_sids', ()) for info in infos)
                if cache_is_needed:
                    self.cached_k[scale_ind], self.cached_v[scale_ind] = _maybe_compress_persistent_kv(
                        scale_ind, k_cur, v_cur, layer_idx=block_idx,
                    )
            if self.caching and isinstance(scale_ind, int) and (context_info is not None):
                _cleanup_cache(self, scale_ind, context_info)
            _rs_plan = _load_restar_plan()
            _rs_path = _rs_plan is not None and keep_idx is None and self.caching and isinstance(scale_ind, int) and (0 <= scale_ind < len(scale_schedule)) and (scale_schedule[scale_ind][0] > 1) and (not sp_manager.sp_on())
            _rs_n_visual = 0
            _rs_packed_hist = None
            k_hist = v_hist = None
            if self.caching and isinstance(scale_ind, int):
                ref_scale_inds = context_info[scale_ind]['ref_sids'] + ref_text_scale_inds
                if ref_scale_inds:
                    k_entries = [self.cached_k[ind] for ind in ref_scale_inds]
                    v_entries = [self.cached_v[ind] for ind in ref_scale_inds]
                    _n_vis_refs = len(context_info[scale_ind]['ref_sids'])
                    _packed_vis = int(getattr(k_entries[0], 'n_vis', 0))
                    _packed_total = int(k_entries[0].shape[2])
                    _packed_tail = _packed_total - _packed_vis
                    _packed_tail_tensor = getattr(k_entries[0], 'text', None)
                    _direct_packed = _rs_path and os.environ.get('INFINITYSTAR_RIQ_ROUTE_DIRECT', '1') == '1' and (_n_vis_refs == 1) and (type(k_entries[0]).__name__ == 'PackedSide') and (type(v_entries[0]).__name__ == 'PackedSide') and (getattr(k_entries[0], 'route_meta', None) is not None) and (0 < _packed_vis <= _packed_total) and (_packed_vis % int(_rs_plan.block_size) == 0) and (0 <= _packed_tail < int(_rs_plan.block_size)) and (_packed_tail == 0 or (isinstance(_packed_tail_tensor, torch.Tensor) and int(_packed_tail_tensor.shape[2]) == _packed_tail))
                    _direct_visual_source = _rs_path and _n_vis_refs == 1 and (_direct_packed or isinstance(k_entries[0], torch.Tensor))
                    if _direct_visual_source:
                        _rs_packed_hist = (k_entries[0], v_entries[0])
                        if len(k_entries) > _n_vis_refs:
                            if len(k_entries) == _n_vis_refs + 1 and isinstance(k_entries[_n_vis_refs], torch.Tensor) and isinstance(v_entries[_n_vis_refs], torch.Tensor):
                                k_hist = k_entries[_n_vis_refs]
                                v_hist = v_entries[_n_vis_refs]
                            else:
                                (k_hist, v_hist) = _materialize_kv_history(k_entries[_n_vis_refs:], v_entries[_n_vis_refs:], dtype=k_cur.dtype, device=k_cur.device)
                        else:
                            k_hist = v_hist = None
                    else:
                        (k_hist, v_hist) = _materialize_kv_history(k_entries, v_entries, dtype=k_cur.dtype, device=k_cur.device)
                    if _rs_path:
                        _rs_n_visual = sum(int(e.shape[2]) for e in k_entries[:_n_vis_refs])
                    else:
                        k_kv = torch.cat([k_hist, k_cur], dim=2)
                        v_kv = torch.cat([v_hist, v_cur], dim=2)
                else:
                    k_kv = k_cur
                    v_kv = v_cur
            else:
                k_kv = k_cur
                v_kv = v_cur
            use_flex = self.use_flex_attn and attn_fn is not None and keep_idx is None and not _rs_path
            if not _rs_path:
                native_gqa = (_dense_gqa_native_enabled() and self.num_key_value_groups > 1
                              and not use_flex and not sp_manager.sp_on())
                if not native_gqa:
                    k_kv = repeat_kv(k_kv, self.num_key_value_groups)
                    v_kv = repeat_kv(v_kv, self.num_key_value_groups)
            scale_factor = self.head_dim ** (-0.5)
            if use_flex:
                L = hidden_states.shape[1]
                attn_output = attn_fn(q_cur.to(v_kv.dtype), k_kv.to(v_kv.dtype), v_kv, scale=scale_factor).transpose(1, 2).reshape(B, L, C)
                if sp_manager.sp_on():
                    attn_output = sp_all_to_all(attn_output, 1, 2)
                return self.o_proj(attn_output)
            if _rs_path:
                from restar.runtime import runtime as _rs_rt
                if _rs_packed_hist is not None:
                    (_rs_kv, _rs_vv) = _rs_packed_hist
                    (_rs_kt, _rs_vt) = (k_hist, v_hist)
                else:
                    (_rs_kv, _rs_vv, _rs_kt, _rs_vt) = _rs_rt.split_history_sources(k_hist, v_hist, _rs_n_visual)
                if _rs_packed_hist is None and _rs_kv is not None:
                    _rs_kv, _rs_vv = _rs_kv.to(torch.bfloat16), _rs_vv.to(torch.bfloat16)
                attn_out = _rs_rt.osr_forward(
                    _rs_plan, q=q_cur.to(torch.bfloat16), q_bthd=q_tmp.to(torch.bfloat16),
                    k_visual=_rs_kv, v_visual=_rs_vv,
                    k_text=_rs_kt.to(torch.bfloat16) if _rs_kt is not None else None,
                    v_text=_rs_vt.to(torch.bfloat16) if _rs_vt is not None else None,
                    k_current=k_cur.to(torch.bfloat16), v_current=v_cur.to(torch.bfloat16),
                    scale=scale_factor, scale_ind=scale_ind, layer=block_idx,
                    scale_schedule=scale_schedule,
                )
            else:
                from flash_attn import flash_attn_func
                attn_out = flash_attn_func(q_cur.permute(0, 2, 1, 3).to(torch.bfloat16), k_kv.permute(0, 2, 1, 3).to(torch.bfloat16), v_kv.permute(0, 2, 1, 3).to(torch.bfloat16), softmax_scale=scale_factor)
            L_q = attn_out.shape[1]
            attn_reshaped = attn_out.reshape(B, L_q, C).to(q_cur.dtype)
            attn_output = self.o_proj(attn_reshaped)
            if sp_manager.sp_on() and keep_idx is None:
                attn_output = sp_all_to_all(attn_output, 1, 2)
            return attn_output
        (B, L, C) = x.shape
        qkv = F.linear(input=x, weight=self.mat_qkv.weight, bias=torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))).view(B, L, 3, self.num_heads, self.head_dim)
        (q, k, v) = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        L_dim = 2
        scale_mul = self.scale_mul_1H11.clamp_max(self.max_scale_mul).exp()
        q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
        v = v.contiguous()
        if sp_manager.sp_on():
            (sdim, gdim) = (1, 2)
            L = L * sp_manager.get_sp_size()
            C = C // sp_manager.get_sp_size()
            q = sp_all_to_all(q, sdim, gdim)
            k = sp_all_to_all(k, sdim, gdim)
            v = sp_all_to_all(v, sdim, gdim)
        (q, k) = apply_rotary_emb(q, k, rope2d_freqs_grid)
        if self.caching:
            if last_repetition_step:
                self.cached_k.append(k)
                self.cached_v.append(v)
            if scale_ind >= 0:
                ref_scale_inds = context_info[scale_ind]['ref_sids']
                k = torch.cat([self.cached_k[0]] + [self.cached_k[ind + 1] for ind in ref_scale_inds] + [k], dim=L_dim)
                v = torch.cat([self.cached_v[0]] + [self.cached_v[ind + 1] for ind in ref_scale_inds] + [v], dim=L_dim)
            ref_scale_2_last_use_scale = [-1] * len(context_info)
            for si in range(len(context_info)):
                for ref_si in context_info[si]['ref_sids']:
                    ref_scale_2_last_use_scale[ref_si] = si
            for ref_si in range(scale_ind):
                if ref_scale_2_last_use_scale[ref_si] < scale_ind and self.cached_k[ref_si + 1] is not None:
                    (tmpk, tmpv) = (self.cached_k[ref_si + 1], self.cached_v[ref_si + 1])
                    self.cached_k[ref_si + 1] = None
                    self.cached_v[ref_si + 1] = None
                    del tmpk, tmpv
        if self.use_flex_attn and attn_fn is not None:
            oup = attn_fn(q.to(v.dtype), k.to(v.dtype), v, scale=self.scale).transpose(1, 2).reshape(B, L, C)
        else:
            from flash_attn import flash_attn_func
            oup = flash_attn_func(q.permute([0, 2, 1, 3]).to(torch.bfloat16), k.permute([0, 2, 1, 3]).to(torch.bfloat16), v.permute([0, 2, 1, 3]).to(torch.bfloat16), softmax_scale=self.scale).reshape(B, L, C)
        if sp_manager.sp_on():
            (sdim, gdim) = (1, 2)
            oup = sp_all_to_all(oup, sdim, gdim)
        return self.proj_drop(self.proj(oup))

class SelfAttnBlock(nn.Module):

    def __init__(self, embed_dim, cond_dim, num_heads, num_key_value_heads, mlp_ratio=4.0, use_flex_attn=False, pad_to_multiplier=1, rope2d_normalized_by_hw=False, mask_type='', context_frames=-1, steps_per_frame=-1, arch='var', qwen_qkvo_bias=False, inject_sync=False):
        super().__init__()
        (self.C, self.D) = (embed_dim, cond_dim)
        self.arch = arch
        self.attn = SelfAttention(embed_dim=embed_dim, num_heads=num_heads, num_key_value_heads=num_key_value_heads, use_flex_attn=use_flex_attn, pad_to_multiplier=pad_to_multiplier, rope2d_normalized_by_hw=rope2d_normalized_by_hw, mask_type=mask_type, context_frames=context_frames, steps_per_frame=steps_per_frame, arch=arch, qwen_qkvo_bias=qwen_qkvo_bias)
        if self.arch == 'qwen':
            self.mlp = Qwen3MLP(hidden_size=embed_dim, intermediate_size=round(embed_dim * mlp_ratio / 256) * 256)
            self.input_layernorm = FastRMSNorm(embed_dim)
            self.post_attention_layernorm = FastRMSNorm(embed_dim)
            self.inject_sync = inject_sync
        else:
            raise ValueError(f'arch {self.arch} not supported')

    def forward(self, x, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn=None, rope2d_freqs_grid=[], scale_schedule=[], scale_ind=0, context_info=None, last_repetition_step=True, ref_text_scale_inds=[], keep_idx=None, block_idx: int=-1):
        """Apply the shared system engine with optional OSR attention and RIQ history."""
        residual = x
        hidden_states = self.input_layernorm(x)
        attn_out = self.attn(hidden_states, attn_bias_or_two_vector, attn_fn, rope2d_freqs_grid, scale_schedule, scale_ind, context_info, last_repetition_step, ref_text_scale_inds, keep_idx, block_idx=block_idx)
        _tail_chunk = int(os.environ.get('INFINITYSTAR_BLOCK_TAIL_CHUNK_LEN', '0'))
        if _tail_chunk > 0 and attn_out.dim() == 3 and (attn_out.shape[1] > _tail_chunk) and (not torch.is_grad_enabled()):
            out = torch.empty_like(residual)
            for _s0 in range(0, attn_out.shape[1], _tail_chunk):
                _sl = slice(_s0, _s0 + _tail_chunk)
                h = residual[:, _sl] + attn_out[:, _sl]
                out[:, _sl] = h + self.mlp(self.post_attention_layernorm(h), scale_ind=scale_ind)
            return out
        _inplace = os.environ.get('INFINITYSTAR_BLOCK_INPLACE_RESIDUAL', '0') == '1' and (not torch.is_grad_enabled())
        if _inplace:
            hidden_states = attn_out.add_(residual)
        else:
            hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp(hidden_states, scale_ind=scale_ind)
        del hidden_states
        out = mlp_out.add_(residual) if _inplace else residual + mlp_out
        return out

class MultipleLayers(nn.Module):

    def __init__(self, ls, num_blocks_in_a_chunk, index):
        super().__init__()
        self._base_index = index
        self.module = nn.ModuleList()
        for i in range(index, index + num_blocks_in_a_chunk):
            self.module.append(ls[i])

    def forward(self, x, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn=None, scale_schedule=None, checkpointing_full_block=False, rope2d_freqs_grid=None, scale_ind=None, context_info=None, last_repetition_step=True, ref_text_scale_inds=[], keep_idx=None):
        """Apply the shared system engine with optional OSR attention and RIQ history."""
        h = x
        for (local_idx, m) in enumerate(self.module):
            block_idx = self._base_index + local_idx
            if checkpointing_full_block:
                h = torch.utils.checkpoint.checkpoint(m, h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, rope2d_freqs_grid, scale_schedule, scale_ind, context_info, last_repetition_step, ref_text_scale_inds, keep_idx, block_idx, use_reentrant=False)
            else:
                h = m(h, cond_BD, ca_kv, attn_bias_or_two_vector, attn_fn, rope2d_freqs_grid, scale_schedule, scale_ind, context_info, last_repetition_step, ref_text_scale_inds, keep_idx, block_idx=block_idx)
        return h
