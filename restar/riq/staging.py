"""RIQ layout-specialized staging for the existing sparse+correction executor.

Key codes are contiguous in the token axis, Value codes in the channel axis.
Separate device programs preserve those layouts and the reference reduction
geometries (joint:4 warps; dense decode:8 warps). The joint path emits pooled
statistics directly in the executor layout. It still materializes BF16 KV;
this is not an on-the-fly INT2 attention mainloop.
"""
import os
import torch
import triton
import triton.language as tl
from .fused_dequant import _unpack, _head_spec, _batch_all_heads

@triton.jit
def _riq_v_history_current_kernel(
    KPacked, KZ, KS, KRaw,
    VPacked, VZ, VS, VRaw,
    KCur, VCur, Codebook,
    KResidualPacked, KResidualSlots, KResidualCodebook,
    VResidualPacked, VResidualSlots, VResidualCodebook,
    KBlockMean, VBlockMean, VBlockRms,
    KOut, VOut, KCOut, VCOut,
    K_LOCAL, V_LOCAL, H_OUT,
    S_HIST: tl.constexpr, S_CUR: tl.constexpr, S_TOTAL: tl.constexpr,
    KC_SB: tl.constexpr, KC_SH: tl.constexpr, KC_SS: tl.constexpr, VC_SB: tl.constexpr, VC_SH: tl.constexpr, VC_SS: tl.constexpr,
    K_NH: tl.constexpr, V_NH: tl.constexpr, K_SP: tl.constexpr, V_SP: tl.constexpr,
    B: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    GROUP: tl.constexpr,
    K_BITS: tl.constexpr, V_BITS: tl.constexpr,
    K_MODE: tl.constexpr, V_MODE: tl.constexpr,
    K_RESIDUAL: tl.constexpr, V_RESIDUAL: tl.constexpr,
    PRESERVE_BLOCK_MEAN: tl.constexpr,
    PRESERVE_V_RMS: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    ALL_HEADS: tl.constexpr = False,
    FULL_POOLED: tl.constexpr = False,
):
    """Decode history, copy current and reduce current in one pass.

    BLOCK_S is the Sol route block (64), so a current program owns the complete
    reduction domain needed for KC=mean(K) and VC=sum(V). Outputs are written
    directly as BTHD; no intermediate BHSD history/current or torch.cat exists.
    """
    so = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    if ALL_HEADS:
        b = tl.program_id(2) // H
        H_OUT = tl.program_id(2) % H
        K_LOCAL = H_OUT
        V_LOCAL = H_OUT
    else:
        b = tl.program_id(2)
    is_hist = so < S_HIST
    is_cur = (so >= S_HIST) & (so < S_TOTAL)
    sc = so - S_HIST
    dd = d[None, :]
    sh = so[:, None]
    hist_mask = is_hist[:, None] & (dd < D)
    cur_mask = is_cur[:, None] & (dd < D)

    if tl.program_id(0) * BLOCK_S < S_HIST:
        if K_MODE == 0 or K_MODE == 3:
            ng = K_SP // GROUP
            grp, within = sh // GROUP, sh % GROUP
            linear = (((((K_LOCAL * B + b) * ng + grp) * D + dd) * GROUP) + within)
            code = _unpack(KPacked, linear, hist_mask, K_BITS)
            aff = ((K_LOCAL * B + b) * ng + grp) * D + dd
            if K_MODE == 3:
                z = 0.0
            else:
                z = tl.load(KZ + aff, mask=hist_mask, other=0.0).to(tl.float32)
            scl = tl.load(KS + aff, mask=hist_mask, other=0.0).to(tl.float32)
            level = tl.load(Codebook + H_OUT * 4 + code,
                            mask=hist_mask, other=0.0).to(tl.float32)
            kh = z + scl * level
        elif K_MODE == 1 or K_MODE == 4:
            ng = K_SP // GROUP
            grp, within = sh // GROUP, sh % GROUP
            linear = (((((b * K_NH + K_LOCAL) * ng + grp) * GROUP + within) * D) + dd)
            code = _unpack(KPacked, linear, hist_mask, K_BITS).to(tl.float32)
            aff = (((b * K_NH + K_LOCAL) * ng + grp) * D) + dd
            if K_MODE == 4:
                z = 0.0
            else:
                z = tl.load(KZ + aff, mask=hist_mask, other=0.0).to(tl.float32)
            scl = tl.load(KS + aff, mask=hist_mask, other=0.0).to(tl.float32)
            kh = z + scl * code
        else:
            linear = (((b * K_NH + K_LOCAL) * S_HIST + sh) * D) + dd
            kh = tl.load(KRaw + linear, mask=hist_mask, other=0.0).to(tl.float32)

        if K_RESIDUAL:
            nb = S_HIST // GROUP
            rblock = sh // GROUP
            rslot = tl.load(
                KResidualSlots + H_OUT * nb + rblock,
                mask=hist_mask, other=-1).to(tl.int32)
            rmask = hist_mask & (rslot >= 0)
            rlinear = ((((rslot * B + b) * GROUP + (sh % GROUP)) * D) + dd)
            rcode = _unpack(KResidualPacked, rlinear, rmask, 2)
            rlevel = tl.load(
                KResidualCodebook + H_OUT * 4 + rcode,
                mask=rmask, other=0.0).to(tl.float32)
            kh += scl * rlevel

        if V_MODE == 1:
            ngc: tl.constexpr = D // GROUP
            cgrp = dd // GROUP
            linear = (((((b * V_NH + V_LOCAL) * S_HIST + sh) * ngc + cgrp) * GROUP)
                      + (dd % GROUP))
            code = _unpack(VPacked, linear, hist_mask, V_BITS).to(tl.float32)
            aff = (((b * V_NH + V_LOCAL) * S_HIST + sh) * ngc) + cgrp
            z = tl.load(VZ + aff, mask=hist_mask, other=0.0).to(tl.float32)
            scl = tl.load(VS + aff, mask=hist_mask, other=0.0).to(tl.float32)
            vh = z + scl * code
        else:
            linear = (((b * V_NH + V_LOCAL) * S_HIST + sh) * D) + dd
            vh = tl.load(VRaw + linear, mask=hist_mask, other=0.0).to(tl.float32)

        if V_RESIDUAL:
            nb = S_HIST // GROUP
            rblock = sh // GROUP
            rslot = tl.load(
                VResidualSlots + H_OUT * nb + rblock,
                mask=hist_mask, other=-1).to(tl.int32)
            rmask = hist_mask & (rslot >= 0)
            rlinear = ((((rslot * B + b) * GROUP + (sh % GROUP)) * D) + dd)
            rcode = _unpack(VResidualPacked, rlinear, rmask, 2)
            rlevel = tl.load(
                VResidualCodebook + H_OUT * 4 + rcode,
                mask=rmask, other=0.0).to(tl.float32)
            vh += scl * rlevel

        # OSR routes and zeroth correction are built from the original per-block
        # K/V means.  Recenter a quantized block onto those same means while all 64
        # rows are resident in this joint decoder.  The metadata is already stored
        # by attach_route_metadata(), so this adds no persistent bytes and removes
        # the selector/correction-vs-exact-decode mismatch.
        if PRESERVE_BLOCK_MEAN:
            hist_block = tl.program_id(0)
            if hist_block * BLOCK_S < S_HIST:
                mean_off = (((b * H + H_OUT) * (S_HIST // BLOCK_S)
                             + hist_block) * D) + d
                mean_mask = d < D
                if K_MODE != 2:
                    decoded_k_mean = tl.sum(
                        tl.where(hist_mask, kh, 0.0), axis=0
                    ) / BLOCK_S
                    target_k_mean = tl.load(
                        KBlockMean + mean_off, mask=mean_mask, other=0.0
                    ).to(tl.float32)
                    kh += (target_k_mean - decoded_k_mean)[None, :]
                if V_MODE != 2:
                    decoded_v_mean = tl.sum(
                        tl.where(hist_mask, vh, 0.0), axis=0
                    ) / BLOCK_S
                    target_v_mean = tl.load(
                        VBlockMean + mean_off, mask=mean_mask, other=0.0
                    ).to(tl.float32)
                    if PRESERVE_V_RMS:
                        centered_v = vh - decoded_v_mean[None, :]
                        decoded_v_rms = tl.sqrt(
                            tl.sum(tl.sum(
                                tl.where(hist_mask, centered_v * centered_v, 0.0),
                                axis=0), axis=0) / (BLOCK_S * D) + 1.0e-12)
                        target_v_rms = tl.load(
                            VBlockRms + (b * H + H_OUT) * (S_HIST // BLOCK_S)
                            + hist_block).to(tl.float32)
                        vh = (target_v_mean[None, :]
                              + centered_v * (target_v_rms / decoded_v_rms))
                    else:
                        vh += (target_v_mean - decoded_v_mean)[None, :]

        kval, vval = kh, vh
        if FULL_POOLED:
            moff = (((b * H + H_OUT) * (S_HIST // BLOCK_S) + tl.program_id(0)) * D) + d
            poff = (((b * (S_TOTAL // BLOCK_S) + tl.program_id(0)) * H + H_OUT) * D) + d
            km = tl.load(KBlockMean + moff, mask=d < D, other=0.0)
            vm = tl.load(VBlockMean + moff, mask=d < D, other=0.0).to(tl.float32)
            tl.store(VCOut + poff, vm * BLOCK_S, mask=d < D)
    else:
        kcur_off = b * KC_SB + H_OUT * KC_SH + sc[:, None] * KC_SS + dd
        vcur_off = b * VC_SB + H_OUT * VC_SH + sc[:, None] * VC_SS + dd
        kc_raw = tl.load(KCur + kcur_off, mask=cur_mask, other=0.0)
        vc_raw = tl.load(VCur + vcur_off, mask=cur_mask, other=0.0)
        kc = kc_raw.to(tl.float32)
        vc = vc_raw.to(tl.float32)
        kval, vval = kc, vc
        block = tl.program_id(0)
        cur_block = block - S_HIST // BLOCK_S
        if block * BLOCK_S >= S_HIST:
            # Match Sol's TMA summary kernels: preserve the BF16 input element type
            # at the reduction boundary and let tl.sum choose its normal accumulator.
            ksum = tl.sum(kc_raw, axis=0)
            vsum = tl.sum(vc_raw, axis=0)
            if FULL_POOLED:
                poff = (((b * (S_TOTAL // BLOCK_S) + block) * H + H_OUT) * D + d)
            else:
                poff = (((b * (S_CUR // BLOCK_S) + cur_block) * H + H_OUT) * D + d)
            pmask = (cur_block >= 0) & (cur_block < S_CUR // BLOCK_S) & (d < D)
            tl.store(VCOut + poff, vsum, mask=pmask)
    out = (((b * S_TOTAL + so[:, None]) * H + H_OUT) * D) + dd
    out_mask = (so[:, None] < S_TOTAL) & (dd < D)
    tl.store(VOut + out, vval, mask=out_mask)


@triton.jit
def _riq_k_stage_kernel(Packed, Scale, Mean, Current, Book, Out, Pool,
                        S: tl.constexpr, C: tl.constexpr, B: tl.constexpr, H: tl.constexpr,
                        SB: tl.constexpr, SH: tl.constexpr, SS: tl.constexpr,
                        FULL: tl.constexpr, OUT_BTHD: tl.constexpr=True, EXTRA_TAIL: tl.constexpr=0):
    block=tl.program_id(0)
    h=tl.program_id(1) % H
    b=tl.program_id(1) // H
    d=tl.arange(0,128)
    t=tl.arange(0,64)
    total:tl.constexpr=S+C+EXTRA_TAIL
    if block < S//64:
        # K bytes are contiguous over tokens inside a per-channel group.
        lin=((((h*B+b)*(S//64)+block)*128+d[:,None])*64+t[None,:])
        code=_unpack(Packed,lin,tl.full((128,64),True,tl.int1),2)
        sc=tl.load(Scale+((h*B+b)*(S//64)+block)*128+d).to(tl.float32)
        level=tl.load(Book+h*4+code).to(tl.float32)
        x=sc[:,None]*level
        km=tl.load(Mean+((b*H+h)*(S//64)+block)*128+d).to(tl.float32)
        x=x+(km-tl.sum(x,1)/64)[:,None]
        if OUT_BTHD:
            off=((b*total+block*64+t[None,:])*H+h)*128+d[:,None]
        else:
            off=((b*H+h)*total+block*64+t[None,:])*128+d[:,None]
        tl.store(Out+off,x)
        if FULL:
            poff=((b*(total//64)+block)*H+h)*128+d
            tl.store(Pool+poff,km)
    else:
        ct=(block-S//64)*64+t
        xc=tl.load(Current+b*SB+h*SH+ct[:,None]*SS+d[None,:])
        oc=((b*total+block*64+t[:,None])*H+h)*128+d[None,:]
        tl.store(Out+oc,xc)
        km=tl.sum(xc,0)/64
        if FULL:
            poff=((b*(total//64)+block)*H+h)*128+d
        else:
            poff=((b*(C//64)+block-S//64)*H+h)*128+d
        tl.store(Pool+poff,km)


@triton.jit
def _riq_v_pair_decode_kernel(
    KPacked, KZ, KS, KRaw,
    VPacked, VZ, VS, VRaw,
    Codebook,
    KResidualPacked, KResidualSlots, KResidualCodebook,
    VResidualPacked, VResidualSlots, VResidualCodebook,
    KBlockMean, VBlockMean, VBlockRms, KOut, VOut,
    K_LOCAL, V_LOCAL, H_OUT,
    S: tl.constexpr, S_TOTAL: tl.constexpr, NB: tl.constexpr, K_NH: tl.constexpr, V_NH: tl.constexpr, K_SP: tl.constexpr, V_SP: tl.constexpr,
    B: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    GROUP: tl.constexpr,
    K_BITS: tl.constexpr, V_BITS: tl.constexpr,
    K_MODE: tl.constexpr, V_MODE: tl.constexpr,
    K_RESIDUAL: tl.constexpr, V_RESIDUAL: tl.constexpr,
    PRESERVE_V_MEAN: tl.constexpr,
    PRESERVE_V_RMS: tl.constexpr,
    OUT_BTHD: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    ALL_HEADS: tl.constexpr = False,
    FULL_POOLED: tl.constexpr = False,
):
    # MODE: 0=RIQ, 1=affine INT2, 2=raw BF16, 3/4=the corresponding
    # OSR-mean-centred Key format without a stored zero-point.
    s = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    if ALL_HEADS:
        b = tl.program_id(2) // H
        H_OUT = tl.program_id(2) % H
        K_LOCAL = H_OUT
        V_LOCAL = H_OUT
    else:
        b = tl.program_id(2)
    mask = (s[:, None] < S) & (d[None, :] < D)
    ss, dd = s[:, None], d[None, :]

    if K_MODE == 0 or K_MODE == 3:
        ng = K_SP // GROUP
        grp, within = ss // GROUP, ss % GROUP
        # codes [bucket_head, B, token_group, D, GROUP]
        linear = (((((K_LOCAL * B + b) * ng + grp) * D + dd) * GROUP) + within)
        code = _unpack(KPacked, linear, mask, K_BITS)
        # affine [bucket_head, B * token_group * D, 1]
        aff = ((K_LOCAL * B + b) * ng + grp) * D + dd
        if K_MODE == 3:
            z = 0.0
        else:
            z = tl.load(KZ + aff, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(KS + aff, mask=mask, other=0.0).to(tl.float32)
        level = tl.load(Codebook + H_OUT * 4 + code, mask=mask, other=0.0).to(tl.float32)
        kval = z + scale * level
    elif K_MODE == 1 or K_MODE == 4:
        ng = K_SP // GROUP
        grp, within = ss // GROUP, ss % GROUP
        # codes [B, bucket_head, token_group, GROUP, D]
        linear = (((((b * K_NH + K_LOCAL) * ng + grp) * GROUP + within) * D) + dd)
        code = _unpack(KPacked, linear, mask, K_BITS).to(tl.float32)
        # affine [B, bucket_head, token_group, 1, D]
        aff = (((b * K_NH + K_LOCAL) * ng + grp) * D) + dd
        if K_MODE == 4:
            z = 0.0
        else:
            z = tl.load(KZ + aff, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(KS + aff, mask=mask, other=0.0).to(tl.float32)
        kval = z + scale * code
    else:
        linear = (((b * K_NH + K_LOCAL) * S + ss) * D) + dd
        kval = tl.load(KRaw + linear, mask=mask, other=0.0).to(tl.float32)

    if K_RESIDUAL:
        rblock = ss // GROUP
        rslot = tl.load(
            KResidualSlots + H_OUT * NB + rblock,
            mask=mask, other=-1).to(tl.int32)
        rmask = mask & (rslot >= 0)
        rlinear = ((((rslot * B + b) * GROUP + (ss % GROUP)) * D) + dd)
        rcode = _unpack(KResidualPacked, rlinear, rmask, 2)
        rlevel = tl.load(
            KResidualCodebook + H_OUT * 4 + rcode,
            mask=rmask, other=0.0).to(tl.float32)
        kval += scale * rlevel

    if V_MODE == 1:
        ngc: tl.constexpr = D // GROUP
        cgrp = dd // GROUP
        # codes [B, bucket_head, S, channel_group, GROUP]
        linear = (((((b * V_NH + V_LOCAL) * S + ss) * ngc + cgrp) * GROUP)
                  + (dd % GROUP))
        code = _unpack(VPacked, linear, mask, V_BITS).to(tl.float32)
        # affine [B, bucket_head, S, channel_group, 1]
        aff = (((b * V_NH + V_LOCAL) * S + ss) * ngc) + cgrp
        z = tl.load(VZ + aff, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(VS + aff, mask=mask, other=0.0).to(tl.float32)
        vval = z + scale * code
    else:
        linear = (((b * V_NH + V_LOCAL) * S + ss) * D) + dd
        vval = tl.load(VRaw + linear, mask=mask, other=0.0).to(tl.float32)

    if V_RESIDUAL:
        rblock = ss // GROUP
        rslot = tl.load(
            VResidualSlots + H_OUT * NB + rblock,
            mask=mask, other=-1).to(tl.int32)
        rmask = mask & (rslot >= 0)
        rlinear = ((((rslot * B + b) * GROUP + (ss % GROUP)) * D) + dd)
        rcode = _unpack(VResidualPacked, rlinear, rmask, 2)
        rlevel = tl.load(
            VResidualCodebook + H_OUT * 4 + rcode,
            mask=rmask, other=0.0).to(tl.float32)
        vval += scale * rlevel

    if K_MODE == 3 or K_MODE == 4:
        hist_block = tl.program_id(0)
        mean_off = (((b * H + H_OUT) * NB + hist_block) * D) + d
        decoded_k_mean = tl.sum(tl.where(mask, kval, 0.0), axis=0) / GROUP
        target_k_mean = tl.load(
            KBlockMean + mean_off, mask=d < D, other=0.0
        ).to(tl.float32)
        kval += (target_k_mean - decoded_k_mean)[None, :]
    if PRESERVE_V_MEAN and V_MODE != 2:
        hist_block = tl.program_id(0)
        mean_off = (((b * H + H_OUT) * NB + hist_block) * D) + d
        decoded_v_mean = tl.sum(tl.where(mask, vval, 0.0), axis=0) / GROUP
        target_v_mean = tl.load(
            VBlockMean + mean_off, mask=d < D, other=0.0
        ).to(tl.float32)
        if PRESERVE_V_RMS:
            centered_v = vval - decoded_v_mean[None, :]
            decoded_v_rms = tl.sqrt(
                tl.sum(tl.sum(tl.where(mask, centered_v * centered_v, 0.0),
                              axis=0), axis=0) / (GROUP * D) + 1.0e-12)
            target_v_rms = tl.load(
                VBlockRms + (b * H + H_OUT) * NB + hist_block
            ).to(tl.float32)
            vval = (target_v_mean[None, :]
                    + centered_v * (target_v_rms / decoded_v_rms))
        else:
            vval += (target_v_mean - decoded_v_mean)[None, :]

    if OUT_BTHD:
        out = (((b * S_TOTAL + ss) * H + H_OUT) * D) + dd
    else:
        out = (((b * H + H_OUT) * S_TOTAL + ss) * D) + dd
    tl.store(VOut + out, vval, mask=mask)


@torch.no_grad()
def decode_history_current_pair_split(kst, vst, k_current, v_current, n_current,
                                *, codebook=None, dtype=torch.bfloat16, full_pooled=False):
    """Return final ``(K,V,KC_current,VC_current)`` without staging/cat.

    K/V are BTHD over ``[packed history | current[:n_current]]``. KC is the
    per-current-block Key mean and VC the Value sum, matching Sol preprocess.
    """
    B, H, S_total_hist, D = kst.shape
    S = int(kst.n_vis)
    C = int(n_current)
    if S > S_total_hist or S % 64 or C % 64:
        raise ValueError(
            "joint history/current kernel requires a full-block quantized "
            "history prefix and full-block current span")
    if tuple(k_current.shape[:2]) != (B, H) or tuple(v_current.shape) != tuple(k_current.shape):
        raise ValueError("current K/V must be matching BHSD tensors")
    if D != 128 or kst.group != 64 or vst.group != 64:
        raise ValueError("joint history/current kernel requires D=128, group=64")
    total = S + C
    ko = torch.empty((B, total, H, D), device=kst.device, dtype=dtype)
    vo = torch.empty_like(ko)
    kco = torch.empty((B, (total if full_pooled else C) // 64, H, D), device=kst.device, dtype=dtype)
    vco = torch.empty_like(kco)
    empty_u8 = torch.empty(1, device=kst.device, dtype=torch.uint8)
    empty_f16 = torch.empty(1, device=kst.device, dtype=torch.float16)
    empty_i16 = torch.empty(1, device=kst.device, dtype=torch.int16)
    empty_f32 = torch.empty(1, device=kst.device, dtype=torch.float32)
    if codebook is None:
        codebook = torch.zeros((H, 4), device=kst.device, dtype=torch.float32)
    else:
        codebook = codebook.to(device=kst.device, dtype=torch.float32).contiguous()
    centered_k = any(b["kind"].endswith("-centered")
                     for b in kst.buckets.values())
    preserve_mean = (
        os.environ.get("INFINITYSTAR_RIQ_MEAN_PRESERVE", "0") == "1"
        or centered_k
    ) and kst.route_meta is not None
    if preserve_mean:
        k_block_mean = kst.route_meta["k_per_batch"].contiguous()
        v_block_mean = kst.route_meta["v_per_batch"].contiguous()
    else:
        k_block_mean = torch.empty(1, device=kst.device, dtype=torch.bfloat16)
        v_block_mean = torch.empty(1, device=kst.device, dtype=torch.bfloat16)
    preserve_v_rms = (
        preserve_mean
        and os.environ.get("INFINITYSTAR_RIQ_RUNTIME_V_RMS", "0") == "1"
        and "v_rms_per_batch" in kst.route_meta
    )
    v_block_rms = (kst.route_meta["v_rms_per_batch"].contiguous()
                   if preserve_v_rms else empty_f16)
    # A full head-dimension tile matches Sol's reduction geometry and avoids
    # four redundant program launches/metadata decodes per route block.
    all_heads = _batch_all_heads(kst, vst)
    grid = (triton.cdiv(total, 64), 1, B * H if all_heads else B)
    for h in range(1 if all_heads else H):
        kmode, kbits, klocal, kb = _head_spec(kst, h)
        vmode, vbits, vlocal, vb = _head_spec(vst, h)
        _riq_v_history_current_kernel[grid](
            empty_u8 if kb is None else kb["packed"],
            empty_f16 if kb is None else kb["z"],
            empty_f16 if kb is None else kb["s"],
            empty_f16 if kmode != 2 else kst.bf16,
            empty_u8 if vb is None else vb["packed"],
            empty_f16 if vb is None else vb["z"],
            empty_f16 if vb is None else vb["s"],
            empty_f16 if vmode != 2 else vst.bf16,
            k_current, v_current, codebook,
            empty_u8 if kst.residual is None else kst.residual["packed"],
            empty_i16 if kst.residual is None else kst.residual["slots"],
            empty_f32 if kst.residual is None else kst.residual["codebook"],
            empty_u8 if vst.residual is None else vst.residual["packed"],
            empty_i16 if vst.residual is None else vst.residual["slots"],
            empty_f32 if vst.residual is None else vst.residual["codebook"],
            k_block_mean, v_block_mean, v_block_rms,
            ko, vo, kco, vco,
            klocal, vlocal, h, S_HIST=S, S_CUR=C, S_TOTAL=total,
            KC_SB=k_current.stride(0), KC_SH=k_current.stride(1),
            KC_SS=k_current.stride(2), VC_SB=v_current.stride(0),
            VC_SH=v_current.stride(1), VC_SS=v_current.stride(2),
            K_NH=(len(kst.bf16_heads) if kb is None else len(kb["heads"])),
            V_NH=(len(vst.bf16_heads) if vb is None else len(vb["heads"])),
            K_SP=(S if kb is None else int(kb["Sp"])),
            V_SP=(S if vb is None else int(vb["Sp"])),
            ALL_HEADS=bool(all_heads),
            B=B, H=H, D=D, GROUP=64,
            K_BITS=kbits, V_BITS=vbits, K_MODE=kmode, V_MODE=vmode,
            K_RESIDUAL=bool(kst.residual is not None),
            V_RESIDUAL=bool(vst.residual is not None),
            PRESERVE_BLOCK_MEAN=bool(preserve_mean),
            PRESERVE_V_RMS=bool(preserve_v_rms),
            BLOCK_S=64, BLOCK_D=128, FULL_POOLED=full_pooled, num_warps=4, num_stages=3)
    assert all_heads and centered_k and preserve_v_rms
    kb=kst.buckets[2]
    _riq_k_stage_kernel[(total//64,B*H)](kb['packed'],kb['s'],k_block_mean,k_current,codebook,ko,kco,S=S,C=C,B=B,H=H,SB=k_current.stride(0),SH=k_current.stride(1),SS=k_current.stride(2),FULL=full_pooled,num_warps=4)
    return ko, vo, kco, vco


@torch.no_grad()
def decode_pair_split(kst, vst, *, codebook=None, dtype=None, bthd=False):
    """Decode a PackedSide K/V pair with fused unpack+dequant stores.

    The output is bitwise-equivalent to the scalar formulas used by
    ``decode_layer`` up to the final BF16 cast. Text tails are copied exactly.
    """
    if tuple(kst.shape) != tuple(vst.shape):
        raise ValueError("packed K/V shapes differ")
    if kst.side != "k" or vst.side != "v":
        raise ValueError("decode_pair expects (key_side, value_side)")
    B, H, S_total, D = kst.shape
    if D != 128 or kst.group != 64 or vst.group != 64:
        raise ValueError("fused RIQ decoder currently requires D=128, group=64")
    if kst.n_vis != vst.n_vis:
        raise ValueError("packed K/V visual lengths differ")
    S = int(kst.n_vis)
    out_dtype = kst.orig_dtype if dtype is None else dtype
    shape = ((B, S_total, H, D) if bthd else (B, H, S_total, D))
    ko = torch.empty(shape, device=kst.device, dtype=out_dtype)
    vo = torch.empty_like(ko)
    empty_u8 = torch.empty(1, device=kst.device, dtype=torch.uint8)
    empty_f16 = torch.empty(1, device=kst.device, dtype=torch.float16)
    empty_i16 = torch.empty(1, device=kst.device, dtype=torch.int16)
    empty_f32 = torch.empty(1, device=kst.device, dtype=torch.float32)
    if codebook is None:
        codebook = torch.zeros((H, 4), device=kst.device, dtype=torch.float32)
    else:
        codebook = codebook.to(device=kst.device, dtype=torch.float32).contiguous()
    centered_k = any(b["kind"].endswith("-centered")
                     for b in kst.buckets.values())
    if centered_k:
        if kst.route_meta is None:
            raise RuntimeError("centred RIQ Key decode requires OSR route metadata")
        k_block_mean = kst.route_meta["k_per_batch"].contiguous()
        v_block_mean = kst.route_meta["v_per_batch"].contiguous()
        nb = int(k_block_mean.shape[2])
    else:
        k_block_mean = torch.empty(1, device=kst.device, dtype=torch.bfloat16)
        v_block_mean = torch.empty(1, device=kst.device, dtype=torch.bfloat16)
        nb = max(1, S // 64)
    preserve_v_rms = (
        os.environ.get("INFINITYSTAR_RIQ_RUNTIME_V_RMS", "0") == "1"
        and kst.route_meta is not None
        and "v_rms_per_batch" in kst.route_meta
    )
    v_block_rms = (kst.route_meta["v_rms_per_batch"].contiguous()
                   if preserve_v_rms else empty_f16)

    block_d = 128 if preserve_v_rms else 64
    all_heads = _batch_all_heads(kst, vst)
    grid = (triton.cdiv(S, 64), triton.cdiv(D, block_d), B * H if all_heads else B)
    for h in range(1 if all_heads else H):
        kmode, kbits, klocal, kb = _head_spec(kst, h)
        vmode, vbits, vlocal, vb = _head_spec(vst, h)
        kp = empty_u8 if kb is None else kb["packed"]
        kz = empty_f16 if kb is None else kb["z"]
        ks = empty_f16 if kb is None else kb["s"]
        kr = empty_f16 if kmode != 2 else kst.bf16
        vp = empty_u8 if vb is None else vb["packed"]
        vz = empty_f16 if vb is None else vb["z"]
        vs = empty_f16 if vb is None else vb["s"]
        vr = empty_f16 if vmode != 2 else vst.bf16
        _riq_v_pair_decode_kernel[grid](
            kp, kz, ks, kr, vp, vz, vs, vr, codebook,
            empty_u8 if kst.residual is None else kst.residual["packed"],
            empty_i16 if kst.residual is None else kst.residual["slots"],
            empty_f32 if kst.residual is None else kst.residual["codebook"],
            empty_u8 if vst.residual is None else vst.residual["packed"],
            empty_i16 if vst.residual is None else vst.residual["slots"],
            empty_f32 if vst.residual is None else vst.residual["codebook"],
            k_block_mean, v_block_mean, v_block_rms, ko, vo,
            klocal, vlocal, h,
            ALL_HEADS=bool(all_heads),
            B=B, H=H, S=S, S_TOTAL=S_total, NB=nb, D=D,
            K_NH=(len(kst.bf16_heads) if kb is None else len(kb["heads"])),
            V_NH=(len(vst.bf16_heads) if vb is None else len(vb["heads"])),
            K_SP=(S if kb is None else int(kb["Sp"])),
            V_SP=(S if vb is None else int(vb["Sp"])),
            GROUP=64, K_BITS=kbits, V_BITS=vbits,
            K_MODE=kmode, V_MODE=vmode,
            K_RESIDUAL=bool(kst.residual is not None),
            V_RESIDUAL=bool(vst.residual is not None),
            PRESERVE_V_MEAN=bool(centered_k or os.environ.get(
                "INFINITYSTAR_RIQ_MEAN_PRESERVE", "0") == "1"),
            PRESERVE_V_RMS=bool(preserve_v_rms),
            OUT_BTHD=bool(bthd),
            BLOCK_S=64, BLOCK_D=block_d,
            num_warps=(8 if block_d == 128 else 4),
        )
    assert all_heads and centered_k and preserve_v_rms
    kb=kst.buckets[2]
    _riq_k_stage_kernel[(S//64,B*H)](kb['packed'],kb['s'],k_block_mean,ko,codebook,ko,empty_f16,S=S,C=0,B=B,H=H,SB=0,SH=0,SS=0,FULL=False,OUT_BTHD=bthd,EXTRA_TAIL=S_total-S,num_warps=4)
    if S < S_total:
        if bthd:
            ko[:, S:].copy_(kst.text.permute(0, 2, 1, 3).to(out_dtype))
            vo[:, S:].copy_(vst.text.permute(0, 2, 1, 3).to(out_dtype))
        else:
            ko[:, :, S:].copy_(kst.text.to(out_dtype))
            vo[:, :, S:].copy_(vst.text.to(out_dtype))
    return ko, vo
