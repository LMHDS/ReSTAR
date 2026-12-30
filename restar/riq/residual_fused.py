"""Fused encoder for OSR-conditioned hierarchical INT2 residuals."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack2(ptr, linear, mask):
    byte = tl.load(ptr + linear // 4, mask=mask, other=0).to(tl.int32)
    return (byte >> ((linear % 4) * 2)) & 3


@triton.jit
def _residual_direct_kernel(
    Packed, Z, Scale, BaseCodebook, Original, BlockMean,
    Pairs, HeadLocal, ResidualCodebook, Out,
    OB, OH, OS,
    S, NB, NH, SP, B, H,
    D: tl.constexpr, SIDE_K: tl.constexpr, BLOCK: tl.constexpr,
    BLOCK_DP: tl.constexpr,
):
    slot = tl.program_id(0)
    b = tl.program_id(1)
    dp = tl.program_id(2) * BLOCK_DP + tl.arange(0, BLOCK_DP)
    r = tl.arange(0, BLOCK)
    rr = r[:, None]
    h = tl.load(Pairs + slot * 2).to(tl.int32)
    block_id = tl.load(Pairs + slot * 2 + 1).to(tl.int32)
    local = tl.load(HeadLocal + h).to(tl.int32)
    s = block_id * BLOCK + rr
    l0 = tl.load(ResidualCodebook + h * 4 + 0).to(tl.float32)
    l1 = tl.load(ResidualCodebook + h * 4 + 1).to(tl.float32)
    l2 = tl.load(ResidualCodebook + h * 4 + 2).to(tl.float32)
    l3 = tl.load(ResidualCodebook + h * 4 + 3).to(tl.float32)
    ng = SP // BLOCK
    ngc: tl.constexpr = D // BLOCK
    packed = tl.zeros((BLOCK, BLOCK_DP), tl.int32)
    for lane in tl.static_range(0, 4):
        dd = dp[None, :] * 4 + lane
        mask = (r[:, None] < BLOCK) & (dd < D)
        if SIDE_K:
            linear = (((((local * B + b) * ng + block_id) * D + dd)
                       * BLOCK) + rr)
            code = _unpack2(Packed, linear, mask)
            aff = ((local * B + b) * ng + block_id) * D + dd
            scale = tl.load(
                Scale + aff, mask=mask, other=0.0).to(tl.float32)
            level = tl.load(
                BaseCodebook + h * 4 + code,
                mask=mask, other=0.0).to(tl.float32)
            base = (scale * level).to(tl.bfloat16).to(tl.float32)
        else:
            cgrp = dd // BLOCK
            linear = (((((b * NH + local) * S + s) * ngc + cgrp)
                       * BLOCK) + (dd % BLOCK))
            code = _unpack2(Packed, linear, mask)
            aff = (((b * NH + local) * S + s) * ngc) + cgrp
            z = tl.load(Z + aff, mask=mask, other=0.0).to(tl.float32)
            scale = tl.load(
                Scale + aff, mask=mask, other=0.0).to(tl.float32)
            base = (z + scale * code.to(tl.float32)).to(
                tl.bfloat16).to(tl.float32)

        mean_off = (((b * H + h) * NB + block_id) * D) + dd
        target = tl.load(
            BlockMean + mean_off, mask=dd < D, other=0.0).to(tl.float32)
        decoded_mean = tl.sum(tl.where(mask, base, 0.0), axis=0) / BLOCK
        base += target - decoded_mean[None, :]
        if SIDE_K:
            # decode_layer stores centered K in BF16, after which the residual
            # encoder enforces the same pooled mean once more in FP32.
            base = base.to(tl.bfloat16).to(tl.float32)
            decoded_mean = tl.sum(
                tl.where(mask, base, 0.0), axis=0) / BLOCK
            base += target - decoded_mean[None, :]

        original = tl.load(
            Original + b * OB + h * OH + s * OS + dd,
            mask=mask, other=0.0).to(tl.float32)
        norm = (original - base) / tl.maximum(tl.abs(scale), 1.0e-8)
        best = tl.abs(norm - l0)
        out_code = tl.zeros(norm.shape, tl.int32)
        dist = tl.abs(norm - l1)
        take = dist < best
        best = tl.where(take, dist, best)
        out_code = tl.where(take, 1, out_code)
        dist = tl.abs(norm - l2)
        take = dist < best
        best = tl.where(take, dist, best)
        out_code = tl.where(take, 2, out_code)
        dist = tl.abs(norm - l3)
        take = dist < best
        out_code = tl.where(take, 3, out_code)
        packed |= out_code << (2 * lane)
    out_off = (((slot * B + b) * BLOCK + r[:, None]) * (D // 4)
               + dp[None, :])
    store_mask = (r[:, None] < BLOCK) & (dp[None, :] < D // 4)
    tl.store(Out + out_off, packed.to(tl.uint8), mask=store_mask)


@triton.jit
def _residual_pack_from_base_kernel(
    Original, Base, ExpandedScale, Pairs, ResidualCodebook, Out,
    OB, OH, OS, BB, BH, BS, SB, SH, SS,
    B: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    BLOCK_DP: tl.constexpr,
):
    slot = tl.program_id(0)
    b = tl.program_id(1)
    dp = tl.program_id(2) * BLOCK_DP + tl.arange(0, BLOCK_DP)
    r = tl.arange(0, BLOCK)
    rr = r[:, None]
    h = tl.load(Pairs + slot * 2).to(tl.int32)
    block_id = tl.load(Pairs + slot * 2 + 1).to(tl.int32)
    s = block_id * BLOCK + rr
    l0 = tl.load(ResidualCodebook + h * 4 + 0).to(tl.float32)
    l1 = tl.load(ResidualCodebook + h * 4 + 1).to(tl.float32)
    l2 = tl.load(ResidualCodebook + h * 4 + 2).to(tl.float32)
    l3 = tl.load(ResidualCodebook + h * 4 + 3).to(tl.float32)
    packed = tl.zeros((BLOCK, BLOCK_DP), tl.int32)
    for lane in tl.static_range(0, 4):
        dd = dp[None, :] * 4 + lane
        mask = (r[:, None] < BLOCK) & (dd < D)
        original = tl.load(
            Original + b * OB + h * OH + s * OS + dd,
            mask=mask, other=0.0).to(tl.float32)
        base = tl.load(
            Base + b * BB + h * BH + s * BS + dd,
            mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(
            ExpandedScale + b * SB + h * SH + s * SS + dd,
            mask=mask, other=1.0).to(tl.float32)
        norm = (original - base) / tl.maximum(tl.abs(scale), 1.0e-8)
        best = tl.abs(norm - l0)
        out_code = tl.zeros(norm.shape, tl.int32)
        dist = tl.abs(norm - l1)
        take = dist < best
        best = tl.where(take, dist, best)
        out_code = tl.where(take, 1, out_code)
        dist = tl.abs(norm - l2)
        take = dist < best
        best = tl.where(take, dist, best)
        out_code = tl.where(take, 2, out_code)
        dist = tl.abs(norm - l3)
        take = dist < best
        out_code = tl.where(take, 3, out_code)
        packed |= out_code << (2 * lane)
    out_off = (((slot * B + b) * BLOCK + r[:, None]) * (D // 4)
               + dp[None, :])
    store_mask = (r[:, None] < BLOCK) & (dp[None, :] < D // 4)
    tl.store(Out + out_off, packed.to(tl.uint8), mask=store_mask)


@triton.jit
def _joint_base_statistics_kernel(
    KPacked, KScale, KBaseCodebook,
    VPacked, VZero, VScale,
    OriginalK, OriginalV, KBlockMean, VBlockMean, VGlobalMean,
    Stats,
    KOB, KOH, KOS, VOB, VOH, VOS,
    S, NB, SP, B: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    BLOCK: tl.constexpr, BLOCK_DP: tl.constexpr, NDP: tl.constexpr,
):
    """Decode both INT2 bases once and emit correction-aware block statistics."""
    cell = tl.program_id(0)
    b = tl.program_id(1)
    dp_id = tl.program_id(2)
    h = cell // NB
    block_id = cell - h * NB
    dp = dp_id * BLOCK_DP + tl.arange(0, BLOCK_DP)
    r = tl.arange(0, BLOCK)
    rr = r[:, None]
    s = block_id * BLOCK + rr
    ng = SP // BLOCK
    ngc: tl.constexpr = D // BLOCK
    k_err = tl.zeros((), tl.float32)
    v_err = tl.zeros((), tl.float32)
    k_var = tl.zeros((), tl.float32)
    v_var = tl.zeros((), tl.float32)
    v_offset = tl.zeros((), tl.float32)
    for lane in tl.static_range(0, 4):
        dd = dp[None, :] * 4 + lane
        mask = (r[:, None] < BLOCK) & (dd < D)

        klin = (((((h * B + b) * ng + block_id) * D + dd)
                 * BLOCK) + rr)
        kcode = _unpack2(KPacked, klin, mask)
        kaff = ((h * B + b) * ng + block_id) * D + dd
        kscale = tl.load(KScale + kaff, mask=mask, other=0.0).to(tl.float32)
        klevel = tl.load(
            KBaseCodebook + h * 4 + kcode,
            mask=mask, other=0.0).to(tl.float32)
        kbase = (kscale * klevel).to(tl.bfloat16).to(tl.float32)

        vlin = (((((b * H + h) * S + s) * ngc + dd // BLOCK)
                 * BLOCK) + (dd % BLOCK))
        vcode = _unpack2(VPacked, vlin, mask)
        vaff = (((b * H + h) * S + s) * ngc) + dd // BLOCK
        vz = tl.load(VZero + vaff, mask=mask, other=0.0).to(tl.float32)
        vscale = tl.load(VScale + vaff, mask=mask, other=0.0).to(tl.float32)
        vbase = (vz + vscale * vcode.to(tl.float32)).to(
            tl.bfloat16).to(tl.float32)

        mean_off = (((b * H + h) * NB + block_id) * D) + dd
        kmean = tl.load(
            KBlockMean + mean_off, mask=dd < D, other=0.0).to(tl.float32)
        vmean = tl.load(
            VBlockMean + mean_off, mask=dd < D, other=0.0).to(tl.float32)
        kbase += kmean - tl.sum(tl.where(mask, kbase, 0.0), axis=0) / BLOCK
        # Match the centred-Key direct decoder's BF16 round and second exact
        # mean repair.  Value uses the same final BF16 storage contract.
        kbase = kbase.to(tl.bfloat16).to(tl.float32)
        kbase += kmean - tl.sum(tl.where(mask, kbase, 0.0), axis=0) / BLOCK
        vbase += vmean - tl.sum(tl.where(mask, vbase, 0.0), axis=0) / BLOCK

        ok = tl.load(
            OriginalK + b * KOB + h * KOH + s * KOS + dd,
            mask=mask, other=0.0).to(tl.float32)
        ov = tl.load(
            OriginalV + b * VOB + h * VOH + s * VOS + dd,
            mask=mask, other=0.0).to(tl.float32)
        k_err += tl.sum(tl.where(mask, (ok - kbase) * (ok - kbase), 0.0))
        v_err += tl.sum(tl.where(mask, (ov - vbase) * (ov - vbase), 0.0))
        k_var += tl.sum(tl.where(mask, (ok - kmean) * (ok - kmean), 0.0))
        v_var += tl.sum(tl.where(mask, (ov - vmean) * (ov - vmean), 0.0))
        vg_off = ((b * H + h) * D) + dd
        vg = tl.load(
            VGlobalMean + vg_off, mask=dd < D, other=0.0).to(tl.float32)
        # One contribution per feature, not once per token row.
        v_offset += tl.sum(
            tl.where(dd < D, (vmean - vg) * (vmean - vg), 0.0))

    out = (((cell * B + b) * NDP + dp_id) * 5)
    tl.store(Stats + out + 0, k_err)
    tl.store(Stats + out + 1, v_err)
    tl.store(Stats + out + 2, k_var)
    tl.store(Stats + out + 3, v_var)
    tl.store(Stats + out + 4, v_offset)


@torch.no_grad()
def _posterior_frontier_mask(
    posterior, stable_core_blocks, stable_budget_blocks, *, gain_ratio=0.0,
):
    """Keep an exact byte budget, optionally requiring confident fringe swaps."""
    flat = posterior.reshape(-1).clone()
    core = torch.as_tensor(
        stable_core_blocks, device=flat.device, dtype=torch.long).reshape(-1)
    stable = torch.as_tensor(
        stable_budget_blocks, device=flat.device, dtype=torch.long).reshape(-1)
    total = int(stable.numel())
    if core.numel() > total:
        raise ValueError("stable core exceeds residual byte budget")
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if core.numel():
        mask[core] = True
    flex = total - int(core.numel())
    if not flex:
        return mask.view_as(posterior)
    if float(gain_ratio) <= 0:
        flat[core] = -torch.inf
        chosen = flat.topk(flex, largest=True, sorted=False).indices
        mask[chosen] = True
        return mask.view_as(posterior)

    # Only the calibrated 2% fringe is replaceable.  Pair the strongest
    # outside candidate with the weakest incumbent and swap only when the
    # posterior ratio clears the global confidence guard.
    fringe = stable[int(core.numel()):]
    outside = torch.ones_like(mask)
    outside[stable] = False
    external = outside.nonzero(as_tuple=False).flatten()
    candidates = external[flat[external].argsort(descending=True)][:flex]
    incumbents = fringe[flat[fringe].argsort(descending=False)]
    paired = min(int(candidates.numel()), int(incumbents.numel()))
    if paired:
        candidate = candidates[:paired]
        incumbent = incumbents[:paired]
        take_candidate = flat[candidate] > float(gain_ratio) * flat[incumbent]
        chosen = torch.where(take_candidate, candidate, incumbent)
        mask[chosen] = True
    if paired < incumbents.numel():
        mask[incumbents[paired:]] = True
    return mask.view_as(posterior)


@torch.no_grad()
def calibrated_osr_base_frontier_mask(
    kst, vst, original_k, original_v, block_prior, stable_core_blocks,
    stable_budget_blocks, *, base_codebook, gain_ratio=0.0,
):
    """Select a fixed-byte residual map from a stable core and local evidence.

    The local evidence is computed before any second-stage code is generated:
    base INT2 error is weighted by the same K/V dispersion envelope that bounds
    the residual left after zeroth-order attention correction.  Multiplication
    by the calibrated correction-aware prior is a parameter-free log-posterior.
    """
    if tuple(kst.shape) != tuple(vst.shape) or tuple(kst.shape) != tuple(original_k.shape):
        raise ValueError("joint residual frontier expects matching K/V tensors")
    B, H, _S_total, D = kst.shape
    S, block = int(kst.n_vis), int(kst.route_block)
    NB = S // block
    if (D != 128 or block != 64 or kst.group != 64 or vst.group != 64
            or not original_k.is_cuda or not original_k.is_contiguous()
            or not original_v.is_contiguous()):
        raise ValueError("joint frontier requires contiguous CUDA BHSD, D=128, block=64")
    kb, vb = kst.buckets.get(2), vst.buckets.get(2)
    if (kb is None or vb is None
            or sorted(kb["heads"]) != list(range(H))
            or sorted(vb["heads"]) != list(range(H))):
        raise ValueError("joint frontier requires an all-INT2 K/V base")
    if kst.route_meta is None:
        raise ValueError("joint frontier requires exact OSR block means")
    kmean = kst.route_meta["k_per_batch"][:, :, :NB].contiguous()
    vmean = kst.route_meta["v_per_batch"][:, :, :NB].contiguous()
    vglobal = vmean.float().mean(dim=2).contiguous()
    prior = torch.as_tensor(
        block_prior, device=original_k.device, dtype=torch.float32)
    if tuple(prior.shape) != (H, NB):
        raise ValueError(f"block prior must be [H,NB]={H, NB}")
    book = torch.as_tensor(
        base_codebook, device=original_k.device, dtype=torch.float32).contiguous()
    if tuple(book.shape) != (H, 4):
        raise ValueError("base codebook must be [H,4]")

    ndp = triton.cdiv(D // 4, 16)
    stats = torch.empty(
        (H * NB, B, ndp, 5), device=original_k.device, dtype=torch.float32)
    _joint_base_statistics_kernel[(H * NB, B, ndp)](
        kb["packed"], kb["s"], book,
        vb["packed"], vb["z"], vb["s"],
        original_k, original_v, kmean, vmean, vglobal, stats,
        original_k.stride(0), original_k.stride(1), original_k.stride(2),
        original_v.stride(0), original_v.stride(1), original_v.stride(2),
        S=S, NB=NB, SP=int(kb["Sp"]), B=B, H=H, D=D,
        BLOCK=block, BLOCK_DP=16, NDP=ndp, num_warps=4, num_stages=2)
    sums = stats.sum(dim=(1, 2))
    token_denom = float(B * block * D)
    feature_denom = float(B * D)
    k_err, v_err, k_var, v_var = (
        sums[:, i] / token_denom for i in range(4))
    v_offset = sums[:, 4] / feature_denom
    bound = (k_var * v_var).clamp_min_(0).sqrt()
    bound += 0.5 * k_var * v_offset.clamp_min(0).sqrt()
    structured = v_err + k_err * (v_var + v_offset)
    posterior = prior.reshape(-1) * structured * bound

    mask = _posterior_frontier_mask(
        posterior.view(H, NB), stable_core_blocks, stable_budget_blocks,
        gain_ratio=gain_ratio)
    return mask, {
        "score": posterior.view(H, NB),
        "statistics": sums.view(H, NB, 5),
    }


@torch.no_grad()
def calibrated_osr_scale_frontier_mask(
    kst, vst, block_prior, stable_core_blocks, stable_budget_blocks, *,
    gain_ratio=0.0,
):
    """Near-zero-cost deployment proxy using resident affine/OSR metadata."""
    if tuple(kst.shape) != tuple(vst.shape):
        raise ValueError("scale frontier expects matching K/V packed tensors")
    B, H, _S_total, D = kst.shape
    S, block = int(kst.n_vis), int(kst.route_block)
    NB = S // block
    kb, vb = kst.buckets.get(2), vst.buckets.get(2)
    if (kb is None or vb is None
            or sorted(kb["heads"]) != list(range(H))
            or sorted(vb["heads"]) != list(range(H))):
        raise ValueError("scale frontier requires an all-INT2 K/V base")
    meta = kst.route_meta
    if meta is None or meta.get("trace") is None:
        raise ValueError("scale frontier requires OSR K/V trace metadata")
    k_trace, v_trace = meta["trace"]
    k_var = k_trace[:, :NB].float() / float(D)
    v_var = v_trace[:, :NB].float() / float(D)
    k_scale2 = kb["s"].float().view(
        H, B, int(kb["Sp"]) // block, D)[:, :, :NB].square().mean(dim=(1, 3))
    v_scale2 = vb["s"].float().view(
        B, H, S, D // block)[:, :, :NB * block].view(
            B, H, NB, block, D // block).square().mean(dim=(0, 3, 4))
    vmean = meta["v_per_batch"][:, :, :NB].float()
    vglobal = vmean.mean(dim=2, keepdim=True)
    v_offset = (vmean - vglobal).square().mean(dim=(0, 3))
    bound = (k_var * v_var).clamp_min_(0).sqrt()
    bound += 0.5 * k_var * v_offset.clamp_min(0).sqrt()
    structured = v_scale2 + k_scale2 * (v_var + v_offset)
    prior = torch.as_tensor(
        block_prior, device=k_var.device, dtype=torch.float32)
    if tuple(prior.shape) != (H, NB):
        raise ValueError(f"block prior must be [H,NB]={H, NB}")
    posterior = prior * structured * bound
    mask = _posterior_frontier_mask(
        posterior, stable_core_blocks, stable_budget_blocks,
        gain_ratio=gain_ratio)
    return mask, {
        "score": posterior,
        "statistics": torch.stack(
            (k_scale2, v_scale2, k_var, v_var, v_offset), dim=-1),
    }


@torch.no_grad()
def encode_hierarchical_residual_fused(
    st, original, pairs, residual_codebook, *, base_codebook=None,
    block_mean=None,
):
    """Return packed slot-major residual codes without intermediate tensors."""
    B, H, S_total, D = st.shape
    S, block = int(st.n_vis), int(st.route_block)
    if not (original.is_cuda and original.is_contiguous()
            and D == 128 and block == 64 and st.group == 64):
        raise ValueError("fused residual encoder requires contiguous CUDA BHSD, D=128, block=64")
    bucket = st.buckets.get(2)
    if bucket is None or sorted(bucket["heads"]) != list(range(H)):
        raise ValueError("fused residual encoder requires an all-INT2 base")
    if block_mean is None:
        raise ValueError("fused residual encoder requires exact per-block means")
    side_k = st.side == "k"
    if side_k and bucket["kind"] != "riq-centered":
        raise ValueError("fused K residual encoder requires centered RIQ INT2")
    if not side_k and bucket["kind"] != "affine":
        raise ValueError("fused V residual encoder requires affine INT2")
    pairs = pairs.to(device=original.device, dtype=torch.int32).contiguous()
    levels = residual_codebook.to(
        device=original.device, dtype=torch.float32).contiguous()
    if base_codebook is None:
        base_codebook = torch.zeros((H, 4), device=original.device, dtype=torch.float32)
    else:
        base_codebook = base_codebook.to(
            device=original.device, dtype=torch.float32).contiguous()
    nslot = int(pairs.shape[0])
    out = torch.empty(
        nslot * B * block * D // 4,
        device=original.device, dtype=torch.uint8)
    if __import__("os").environ.get(
            "INFINITYSTAR_RIQ_DIRECT_RESIDUAL_ENCODE", "1") == "1":
        head_local = torch.empty(
            H, device=original.device, dtype=torch.int32)
        for local, head in enumerate(bucket["heads"]):
            head_local[head] = local
        empty = torch.empty(1, device=original.device, dtype=torch.float16)
        grid = (nslot, B, triton.cdiv(D // 4, 16))
        _residual_direct_kernel[grid](
            bucket["packed"], empty if side_k else bucket["z"], bucket["s"],
            base_codebook, original, block_mean.contiguous(),
            pairs, head_local, levels, out,
            original.stride(0), original.stride(1), original.stride(2),
            S=S, NB=S // block, NH=len(bucket["heads"]),
            SP=int(bucket["Sp"]), B=B, H=H, D=D,
            SIDE_K=side_k, BLOCK=block, BLOCK_DP=16,
            num_warps=8, num_stages=2)
        return out
    # The complete reconstructed base is already a tested public boundary of
    # RIQ.  Reusing it here makes residual-code generation bit-stable while the
    # kernel fuses the selected gather, normalization, nearest-level assignment
    # and packing.  This buffer exists only during cache creation.
    from restar.riq.packed import decode_layer, _tier2_scale_for_head
    base = decode_layer(
        st, codebook=base_codebook if side_k else None,
        dtype=torch.bfloat16).float()
    target = block_mean[:, :, :S // block].float()
    shaped = base[:, :, :S].view(B, H, S // block, block, D)
    shaped += (target - shaped.mean(3)).unsqueeze(3)
    expanded_scale = torch.stack(
        [_tier2_scale_for_head(st, head) for head in range(H)], dim=1)
    grid = (nslot, B, triton.cdiv(D // 4, 16))
    _residual_pack_from_base_kernel[grid](
        original, base, expanded_scale, pairs, levels, out,
        original.stride(0), original.stride(1), original.stride(2),
        base.stride(0), base.stride(1), base.stride(2),
        expanded_scale.stride(0), expanded_scale.stride(1),
        expanded_scale.stride(2),
        B=B, D=D, BLOCK=block,
        BLOCK_DP=16, num_warps=8, num_stages=2)
    return out


@torch.no_grad()
def prewarm_hierarchical_residual_encoder(device="cuda"):
    """Load the two shape-dynamic K/V kernels before measured inference."""
    dev = torch.device(device)
    B, H, S, D, block = 2, 8, 64, 128, 64
    original = torch.zeros((B, H, S, D), device=dev, dtype=torch.bfloat16)
    block_mean = torch.zeros((B, H, 1, D), device=dev, dtype=torch.bfloat16)
    pairs = torch.tensor([[0, 0]], device=dev, dtype=torch.int32)
    head_local = torch.arange(H, device=dev, dtype=torch.int32)
    base_book = torch.tensor(
        [[-1.0, -0.33333334, 0.33333334, 1.0]] * H,
        device=dev, dtype=torch.float32)
    residual_book = base_book.clone()
    n_codes = B * H * S * D
    packed = torch.zeros(n_codes // 4, device=dev, dtype=torch.uint8)
    # Both K and V store 2,048 affine values at this synthetic shape.
    scale = torch.ones(H * B * (S // block) * D,
                       device=dev, dtype=torch.float16)
    v_affine = torch.zeros(B * H * S * (D // block),
                           device=dev, dtype=torch.float16)
    out = torch.empty(B * block * D // 4, device=dev, dtype=torch.uint8)
    grid = (1, B, triton.cdiv(D // 4, 16))
    common = dict(
        S=S, NB=1, NH=H, SP=S, B=B, H=H, D=D,
        BLOCK=block, BLOCK_DP=16, num_warps=8, num_stages=2)
    _residual_direct_kernel[grid](
        packed, v_affine, scale, base_book, original, block_mean,
        pairs, head_local, residual_book, out,
        original.stride(0), original.stride(1), original.stride(2),
        SIDE_K=True, **common)
    _residual_direct_kernel[grid](
        packed, v_affine, torch.ones_like(v_affine), base_book,
        original, block_mean, pairs, head_local, residual_book, out,
        original.stride(0), original.stride(1), original.stride(2),
        SIDE_K=False, **common)
    return out
