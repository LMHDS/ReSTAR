"""RIQ packed history storage and original block statistics.

The release uses INT2 centered key codes and INT2 value residuals on complete
64-token history blocks. Means, routing moments, and restoration metadata are
retained separately; incomplete/protected tails remain BF16. The read view
selects reconstruction or interaction-fitted K scales without copying codes.
Fused decoding and layout preparation are implemented in riq_staging and
riq_fused_dequant. Arithmetic order is preserved for checkpoint reproducibility.
"""
import os

import torch

GROUP = 64
FP16_MIN_POS = 2.0 ** -24        # smallest positive fp16 subnormal
ROUTE_BLOCK = 64                 # OSR deployment block; exactly one Key group
FORMAT_VERSION = 4               # 4 supports OSR-mean-centred K buckets


def key_codebook(n_heads, device):
    """Uniform INT2 midpoints. Scale and offset are fitted for each key block."""
    levels = torch.tensor([0.125, 0.375, 0.625, 0.875], dtype=torch.float32, device=device)
    return levels.expand(int(n_heads), -1).contiguous()


# --------------------------------------------------------------------------- #
# bit packing
# --------------------------------------------------------------------------- #

def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 codes in [0, 2**bits) into dense bytes, little-endian within
    each byte. Returns a flat uint8 buffer; the caller keeps the shape."""
    per_byte = 8 // bits
    flat = codes.reshape(-1)
    pad = (-flat.numel()) % per_byte
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    flat = flat.view(-1, per_byte)
    out = torch.zeros(flat.shape[0], dtype=torch.uint8, device=codes.device)
    for i in range(per_byte):
        out |= flat[:, i] << (bits * i)
    return out


def unpack_codes(packed: torch.Tensor, bits: int, n: int, shape=None) -> torch.Tensor:
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    shifts = torch.arange(per_byte, device=packed.device, dtype=torch.uint8) * bits
    out = ((packed[:, None] >> shifts[None, :]) & mask).reshape(-1)[:n]
    return out.view(shape) if shape is not None else out


# --------------------------------------------------------------------------- #
# Uniform affine, both group axes
# --------------------------------------------------------------------------- #

def _affine_encode(x, bits, side, g):
    """[B,H,S,D] -> (codes uint8, mn fp16, s fp16, Sp).

    Affine convention: the scale is derived from the *unrounded* min,
    then rounded to fp16, then floored -- flooring before the round-trip is what
    lets a constant group divide by zero.
    """
    qmax = (1 << bits) - 1
    B, H, S, D = x.shape
    xf = x.float()
    if side == "k":
        pad = (-S) % g
        if pad:
            xf = torch.cat([xf, xf[:, :, -1:].expand(B, H, pad, D)], dim=2)
        Sp = xf.shape[2]
        grp = xf.view(B, H, Sp // g, g, D)
        red = 3
    else:
        Sp = S
        grp = xf.view(B, H, S, D // g, g)
        red = -1
    mn = grp.amin(red, keepdim=True)
    s = (grp.amax(red, keepdim=True) - mn) / qmax
    s = s.half().float().clamp_min(FP16_MIN_POS)
    mn = mn.half().float()
    q = ((grp - mn) / s).round_().clamp_(0, qmax).to(torch.uint8)
    return q, mn.half(), s.half(), Sp


def _affine_decode(codes, mn, s, bits, side, g, B, H, S, D, Sp, dtype):
    mnf, sf = mn.float(), s.float()
    if side == "k":
        deq = (codes.float() * sf + mnf).view(B, H, Sp, D)[:, :, :S]
    else:
        deq = (codes.float() * sf + mnf).view(B, H, S, D)
    return deq.to(dtype)


# --------------------------------------------------------------------------- #
# RIQ, Keys at 2-bit
# --------------------------------------------------------------------------- #

def _riq_rows(x_bhsd, g):
    """[B,H,S,D] -> padded [B,H,Sp,D] plus Sp. Groups run along tokens within
    one channel, so padding repeats the last token."""
    B, H, S, D = x_bhsd.shape
    pad = (-S) % g
    xf = x_bhsd.float()
    if pad:
        xf = torch.cat([xf, xf[:, :, -1:].expand(B, H, pad, D)], 2)
    return xf, xf.shape[2]


def _rows(xf_h, B, Sp, D, g):
    return xf_h.view(B, Sp // g, g, D).permute(0, 1, 3, 2).reshape(-1, g)


def _unrows(rows, B, Sp, D, g):
    return rows.view(B, Sp // g, D, g).permute(0, 1, 3, 2).reshape(B, Sp, D)


def _affine_lsq(x, cval, z, s):
    """Least-squares (z, s) for x ~ z + s * cval, per row. Rows whose assigned
    codebook values are constant have no gradient in s and keep their affine.

    The unweighted affine fit preserves its arithmetic order: the moment form below, the 1e-8 floors and the
    two-part `ok` test all change which rows keep their old affine, and the
    frozen corner tables were measured with exactly these. Any rewrite into the
    algebraically equivalent centred-sum form moves a few hundred elements per
    million.
    """
    mx, mc = x.mean(1, keepdim=True), cval.mean(1, keepdim=True)
    cov = (x * cval).mean(1, keepdim=True) - mx * mc
    var = (cval * cval).mean(1, keepdim=True) - mc * mc
    s_new = cov / var.clamp_min(1e-8)
    ok = (var > 1e-8) & (s_new.abs() > 1e-8)
    return torch.where(ok, mx - s_new * mc, z), torch.where(ok, s_new, s)


def _riq_encode(x, C, g, iters=3, affine_dtype=torch.float16):
    """[B,H,S,D] -> (codes uint8 [.., g], z, s, Sp) with the codebook frozen.

    `affine_dtype` is the storage precision of (z, s). fp16 is what the
    3.03 bits/element storage model prices; the clamp after the round-trip
    matters because a tiny s underflows to exactly 0 in fp16.
    """
    B, H, S, D = x.shape
    xf, Sp = _riq_rows(x, g)
    n_rows = B * (Sp // g) * D
    codes = torch.empty((H, n_rows, g), dtype=torch.uint8, device=x.device)
    zs = torch.empty((H, n_rows, 1), dtype=affine_dtype, device=x.device)
    ss = torch.empty((H, n_rows, 1), dtype=affine_dtype, device=x.device)
    for h in range(H):
        row = _rows(xf[:, h], B, Sp, D, g)
        lv = C[h].to(x.device, torch.float32)
        z = row.amin(1, keepdim=True)
        s = (row.amax(1, keepdim=True) - z).clamp_min(1e-8)
        for _ in range(iters):
            a = ((row - z) / s).unsqueeze(-1).sub(lv).abs().argmin(-1)
            z, s = _affine_lsq(row, lv[a], z, s)
        if affine_dtype is not torch.float32:
            # Round first, then assign against what will actually be stored.
            z = z.to(affine_dtype).float()
            s = s.to(affine_dtype).float().clamp_min(FP16_MIN_POS)
        a = ((row - z) / s).unsqueeze(-1).sub(lv).abs().argmin(-1)
        codes[h] = a.to(torch.uint8)
        zs[h] = z.to(affine_dtype)
        ss[h] = s.to(affine_dtype)
    return codes, zs, ss, Sp


def _riq_decode(codes, C, z, s, g, B, H, S, D, Sp, dtype):
    out = torch.empty((B, H, Sp, D), dtype=torch.float32, device=codes.device)
    for h in range(H):
        lv = C[h].to(codes.device, torch.float32)
        vals = z[h].float() + s[h].float() * lv[codes[h].long()]
        out[:, h] = _unrows(vals, B, Sp, D, g)
    return out[:, :, :S].to(dtype)


# --------------------------------------------------------------------------- #
# mixed-tier container
# --------------------------------------------------------------------------- #

@torch.no_grad()
def _pool_blocks(vis, block):
    """Per-route-block mean of the pre-quantization history, plus valid counts.

    Returns bf16 [NB, H, D] and uint16 [NB], with NB covering the short final
    block as well. Whole blocks are reduced exactly as
    `cross_scale_route.pooled_block_scores` reduces them -- mean over the CFG
    batch and over the block's tokens, in the source dtype -- so a selector
    reading this metadata reproduces the CSR the runtime builds today rather than
    approximating it. The selector only ever looks at whole blocks; the short
    tail is stored for the omitted-tail correction, which needs its true token
    count to weight it.
    """
    B, H, S, D = vis.shape
    nb = (S + block - 1) // block
    full = S // block
    pooled = torch.empty((nb, H, D), dtype=vis.dtype, device=vis.device)
    count = torch.zeros(nb, dtype=torch.int32, device=vis.device)
    if full:
        pooled[:full] = (vis[:, :, :full * block]
                         .reshape(B, H, full, block, D).mean(dim=(0, 3))
                         .permute(1, 0, 2))
        count[:full] = block
    if full < nb:
        pooled[full] = vis[:, :, full * block:].mean(dim=(0, 2))
        count[full] = S - full * block
    return pooled, count.to(torch.uint16)


class PackedSide:
    """One layer, one side (K or V), heads at mixed tiers.

    Heads are bucketed by tier so each bucket is one contiguous packed buffer.
    `nbytes` counts what is actually resident: codes, fp16 affine, BF16 heads and
    the untouched text tail.
    """

    __slots__ = ("layer", "side", "tiers", "group", "shape", "orig_dtype", "n_vis",
                 "buckets", "bf16_heads", "bf16", "text", "scale_ind", "kind",
                 "quant_type", "format_version", "route_block", "pooled",
                 "valid_count", "route_meta", "residual", "riq")

    def __init__(self, layer, side, tiers, group, shape, orig_dtype, n_vis,
                 scale_ind=None):
        self.format_version = FORMAT_VERSION
        # Per-route-block summary of the PRE-quantization history, in bf16.
        # `pooled` is what the selector consumes, so routing can run off the
        # compressed cache without decoding it; the omitted-tail correction will
        # later need the same statistic on the Value side, and `valid_count`
        # is what makes the final short block usable by both.
        self.route_block = ROUTE_BLOCK
        self.pooled = None          # bf16 [NB, H, D]
        self.valid_count = None     # uint16 [NB]
        # Joint K/V summaries are attached to the Key container after both
        # sides have been encoded.  They let OSR select and correct directly
        # from the packed cache, before any token-level BF16 materialisation.
        self.route_meta = None
        # Optional OSR-conditioned 2-bit hierarchical residual.  It is sparse
        # over (KV head, route block), shares the base bucket's affine scale,
        # and therefore stores only codes plus a compact block->slot map.
        self.residual = None
        # Alternate K scale belongs to this cache and dies with it.
        self.riq = None
        self.layer = int(layer)
        self.side = side
        self.tiers = tuple(int(t) for t in tiers)
        self.group = int(group)
        self.shape = tuple(int(d) for d in shape)
        self.orig_dtype = orig_dtype
        self.n_vis = int(n_vis)
        self.buckets = {}          # bits -> dict(heads, packed, n_codes, cshape, z, s, Sp)
        self.bf16_heads = []
        self.bf16 = None
        self.text = None
        # Persistent-KV entry protocol: the model's materialize path reads these.
        self.scale_ind = scale_ind
        self.kind = side
        self.quant_type = "riq-mixed"   # set to uniform-int{n} by the control path

    @property
    def device(self):
        if self.bf16 is not None:
            return self.bf16.device
        if self.text is not None:
            return self.text.device
        return next(iter(self.buckets.values()))["packed"].device

    def num_tokens(self) -> int:
        return int(self.shape[2])

    def nbytes(self) -> int:
        total = 0
        for b in self.buckets.values():
            for t in (b["packed"], b["z"], b["s"]):
                total += t.numel() * t.element_size()
        for t in (self.bf16, self.text):
            if t is not None:
                total += t.numel() * t.element_size()
        if self.route_meta is not None:
            for t in self.route_meta.values():
                if isinstance(t, torch.Tensor):
                    # A CFG-shared proxy is exposed as an expanded [B,...]
                    # view so every existing selector/decode consumer keeps
                    # the same contract.  Count its one physical backing
                    # allocation, not the logical elements of the stride-0
                    # batch view.
                    total += (t.untyped_storage().nbytes()
                              if any(s == 0 for s in t.stride())
                              else t.numel() * t.element_size())
                elif isinstance(t, (tuple, list)):
                    total += sum(x.numel() * x.element_size()
                                 for x in t if isinstance(x, torch.Tensor))
        if self.residual is not None:
            for name, t in self.residual.items():
                if name == "block_mean":
                    # Borrowed from the Key container's existing OSR metadata.
                    # It is not another resident allocation owned by this side.
                    continue
                if isinstance(t, torch.Tensor):
                    total += t.numel() * t.element_size()
        if self.riq is not None:
            active = self.buckets[2]["s"]
            t = (self.riq["k_dense_scale"]
                 if active is self.riq["k_sparse_scale"]
                 else self.riq["k_sparse_scale"])
            total += t.numel() * t.element_size()
        return int(total)

    def for_consumer(self, scale_ind: int):
        """Shallow, immutable-scale view for the designated sparse consumers.

        Codes and all shared metadata alias the resident cache. No tensor is
        copied, no global cache is mutated, and dense consumers retain the
        original reconstruction scale.
        """
        if self.riq is None or int(scale_ind) not in self.riq["consumer_scales"]:
            return self
        view = object.__new__(type(self))
        for name in self.__slots__:
            setattr(view, name, getattr(self, name))
        view.buckets = dict(self.buckets)
        view.buckets[2] = dict(self.buckets[2], s=self.riq["k_sparse_scale"])
        return view

    def visual_bits_per_element(self) -> float:
        """Bits per stored visual element, text tail and codebook excluded."""
        B, H, _, D = self.shape
        n = B * H * self.n_vis * D
        vis = self.nbytes() - (0 if self.text is None
                               else self.text.numel() * self.text.element_size())
        return 8.0 * vis / max(1, n)


@torch.no_grad()
def encode_layer(x, *, layer, side, tiers, codebook=None, n_vis=None, group=GROUP,
                 iters=3, affine_dtype=torch.float16, scale_ind=None,
                 quantizer="frozen", store_pooled=None) -> PackedSide:
    """Quantize [B, H, S, D] history into a PackedSide.

    `tiers` is one of {2, 4, 16} per KV head. `codebook` is the frozen
    [H, 2**2] level table for this layer, required when any Key head is at
    2-bit. `n_vis` splits visual from text; the text tail is stored raw.

    `quantizer` selects what a 2-bit Key means:

      "frozen"  RIQ affine fit with fixed midpoint initialization
      "affine"    plain Uniform affine at every tier, i.e. the uniform control

    The uniform control shares this container on purpose, so a comparison against
    it measures the quantizer rather than two different packing schemes.

    `store_pooled` defaults to True on the Key side and False on the Value side:
    routing reads K_mean, and only the omitted-tail correction would read V_mean.
    Pass True explicitly to store it once that feature is enabled, and count its
    storage then.
    """
    if quantizer not in ("frozen", "affine"):
        raise ValueError(f"quantizer must be 'frozen' or 'affine', got {quantizer!r}")
    if x.ndim != 4:
        raise ValueError(f"expected [B, H, S, D], got {tuple(x.shape)}")
    B, H, S, D = x.shape
    if len(tiers) != H:
        raise ValueError(f"tiers has {len(tiers)} entries for {H} KV heads")
    if side not in ("k", "v"):
        raise ValueError(f"side must be 'k' or 'v', got {side!r}")
    n_vis = S if n_vis is None else min(int(n_vis), S)
    if side == "v" and D % group:
        raise ValueError(f"head_dim {D} is not a multiple of group {group}")

    st = PackedSide(layer, side, tiers, group, x.shape, x.dtype, n_vis, scale_ind)
    vis = x[:, :, :n_vis]
    st.text = x[:, :, n_vis:].contiguous() if n_vis < S else None
    # Keys carry pooled metadata by default because routing needs it; Values do
    # not, because only the omitted-tail correction would read V_mean and that is
    # off. Storing it unconditionally would put its cost into every reported
    # bits/element figure for a feature nothing currently uses.
    if store_pooled is None:
        store_pooled = side == "k"
    if store_pooled:
        st.pooled, st.valid_count = _pool_blocks(vis, ROUTE_BLOCK)

    by_tier = {}
    for h, b in enumerate(tiers):
        by_tier.setdefault(int(b), []).append(h)

    for bits, heads in sorted(by_tier.items()):
        sel = vis[:, heads]
        if bits >= 16:
            st.bf16_heads = list(heads)
            st.bf16 = sel.contiguous()
            continue
        if side == "k" and bits == 2 and quantizer == "frozen":
            if codebook is None:
                raise ValueError("2-bit Keys need the frozen codebook")
            C = codebook[heads] if codebook.dim() > 1 else codebook
            use_fused_encode = (
                os.environ.get("INFINITYSTAR_RIQ_FUSED_ENCODE", "0") == "1"
                and affine_dtype is torch.float16
                and sel.is_cuda
                and sel.dtype in (torch.bfloat16, torch.float16)
                and group == 64
                and sel.shape[-1] == 128
            )
            if use_fused_encode:
                from restar.riq.encode_fused import riq_encode_fused
                codes, z, s, Sp = riq_encode_fused(sel, C, group, iters)
            else:
                codes, z, s, Sp = _riq_encode(sel, C, group, iters, affine_dtype)
            kind = "riq"
        else:
            if (side == "v" and bits == 2
                    and os.environ.get("INFINITYSTAR_RIQ_ENABLE", "0") == "1"):
                if group != 64 or n_vis % 64 or sel.dtype != torch.bfloat16:
                    raise ValueError("RIQ requires complete BF16 64-token blocks")
                from restar.riq.codec import encode_v
                mean = sel.reshape(B, len(heads), n_vis // 64, 64, D).mean(3)
                codes, z, s, Sp = encode_v(sel.contiguous(), mean, 3)
                st.format_version = 5
            else:
                codes, z, s, Sp = _affine_encode(sel, bits, side, group)
            kind = "affine"
        # Every quantized Key group is exactly one OSR route block.  When OSR
        # already persists the original per-batch block mean for selection and
        # correction, storing another affine zero-point is redundant.  For
        # complete groups the fused decoder can start from scale*codebook and
        # recenter onto that exact mean inside the same CTA.  Keep the legacy
        # affine for a short final group, whose mean is not route metadata.
        centered = (
            side == "k"
            and n_vis % group == 0
            and os.environ.get("INFINITYSTAR_RIQ_OSR_CENTERED_K", "0") == "1"
        )
        if centered:
            kind += "-centered"
            z = z.new_empty((0,))
        st.buckets[bits] = {
            "heads": list(heads), "kind": kind, "cshape": tuple(codes.shape),
            "n_codes": int(codes.numel()), "packed": pack_codes(codes, bits),
            "z": z.contiguous(), "s": s.contiguous(), "Sp": int(Sp),
        }
    if quantizer == "affine":
        st.quant_type = f"uniform-int{max(t for t in st.tiers if t < 16)}" \
            if any(t < 16 for t in st.tiers) else "uniform-bf16"
    return st


@torch.no_grad()
def attach_route_metadata(kst: PackedSide, vst: PackedSide,
                          k: torch.Tensor, v: torch.Tensor,
                          block: int = ROUTE_BLOCK) -> None:
    """Persist the summaries needed by OSR and zeroth correction.

    This is deliberately computed while the original BF16 K/V are live.  The
    old runtime reconstructed the same summaries after decoding the complete
    compressed history on every consumer call.  Storing them once moves that
    work to cache creation and makes route selection independent of token-level
    materialisation.
    """
    if k.shape != v.shape or tuple(k.shape) != tuple(kst.shape):
        raise ValueError("route metadata expects matching original and packed K/V")
    if int(block) != int(kst.route_block) or kst.route_block != vst.route_block:
        raise ValueError("route metadata block does not match packed format")
    B, H, S, D = k.shape
    n_full = int(kst.n_vis) // block
    if n_full == 0:
        kst.route_meta = None
        return
    stop = n_full * block
    k_pb = k[:, :, :stop].reshape(B, H, n_full, block, D).mean(3)
    v_pb = v[:, :, :stop].reshape(B, H, n_full, block, D).mean(3)
    preserve_v_rms = (
        os.environ.get("INFINITYSTAR_RIQ_RUNTIME_V_RMS", "0") == "1"
    )
    if preserve_v_rms:
        # One scalar captures the second central moment of each live V block.
        # The exact per-channel mean is already required by OSR correction;
        # mean + RMS lets the decoder repair INT2's systematic variance
        # inflation with a single broadcast multiply.  Compute E[V^2]-E[V]^2
        # to avoid materialising a full centred tensor at cache creation.
        v_sq = (v[:, :, :stop].float().square()
                .reshape(B, H, n_full, block, D).mean(dim=(3, 4)))
        v_mean_sq = v_pb.float().square().mean(dim=-1)
        v_rms = torch.sqrt(torch.clamp(v_sq - v_mean_sq, min=0.0)) \
            .to(torch.float16).contiguous()
    else:
        v_rms = None
    kt = (k[:, :, :stop].reshape(B, H, n_full, block, D)
          .permute(1, 2, 0, 3, 4).reshape(H, n_full, B * block, D))
    vt = (v[:, :, :stop].reshape(B, H, n_full, block, D)
          .permute(1, 2, 0, 3, 4).reshape(H, n_full, B * block, D))
    from restar.ops.output_risk_selector import rank1_block_moments
    w, u, lam, k_trace, v_trace = rank1_block_moments(
        kt.float(), vt.float())
    mom = (w.to(torch.bfloat16),
           torch.linalg.vector_norm(u.float(), dim=-1), lam.float())
    trace = (k_trace.float(), v_trace.float())
    cfg_shared = (
        B > 1
        and os.environ.get("INFINITYSTAR_RIQ_CFG_SHARED_PROXY", "0") == "1"
    )
    if cfg_shared:
        # The route is shared by both classifier-free-guidance halves.  Their
        # visual block means are almost identical for K and differ only mildly
        # for V; storing one shared proxy is sufficient for selection and the
        # positive tail correction.  An expanded stride-0 view preserves the
        # long-standing [B,H,NB,D] consumer ABI without duplicating resident
        # storage.  CuTe-facing paths already stage/transpose this metadata.
        k_base = k_pb.mean(0, keepdim=True).to(torch.bfloat16).contiguous()
        v_base = v_pb.mean(0, keepdim=True).to(torch.bfloat16).contiguous()
        k_store = k_base.expand(B, -1, -1, -1)
        v_store = v_base.expand(B, -1, -1, -1)
    else:
        k_store = k_pb.to(torch.bfloat16)
        v_store = v_pb.to(torch.bfloat16)
    kst.route_meta = {
        "block": int(block),
        "n_full": int(n_full),
        "valid_count": torch.full((n_full,), block, dtype=torch.float32,
                                  device=k.device),
        # Runtime dispersion consumes W in BF16 and only ||U||, never U itself.
        # Persist exactly those representations instead of two full FP32 D-vectors.
        "mom": mom,
        "mom_u_is_norm": True,
        "trace": trace,
        # Sol's correction is per CFG half, unlike the shared selector mask.
        "k_per_batch": k_store,
        "v_per_batch": v_store,
        "cfg_shared": cfg_shared,
    }
    if v_rms is not None:
        kst.route_meta["v_rms_per_batch"] = v_rms
    # The shared selector means are exactly the mean of the per-CFG summaries
    # already required by zeroth correction.  Keeping both representations
    # permanently duplicates two [H, NB, D] BF16 tensors per cached layer.
    if os.environ.get("INFINITYSTAR_RIQ_ROUTE_META_COMPACT", "0") != "1":
        kst.route_meta["k_mean"] = k_pb.mean(0).to(torch.bfloat16)
        kst.route_meta["v_mean"] = v_pb.mean(0).to(torch.bfloat16)


    if os.environ.get("INFINITYSTAR_RIQ_ENABLE", "0") == "1":
        if (set(kst.tiers) != {2} or set(vst.tiers) != {2}
                or kst.buckets[2]["kind"] != "riq-centered"):
            raise ValueError("RIQ requires centered all-INT2 K/V")
        if os.environ.get("INFINITYSTAR_RIQ_RUNTIME_ONLY", "0") != "1":
            raise ValueError("RIQ requires the fixed midpoint Key levels")
        from restar.riq.codec import fit_k_scales
        consumers = tuple(int(x) for x in os.environ.get(
            "INFINITYSTAR_RIQ_SPARSE_READ_SCALES", "39,40,41").split(","))
        kst.riq = {"k_dense_scale": kst.buckets[2]["s"],
                   "k_sparse_scale": fit_k_scales(kst, k, v, ridge=float(os.environ.get("INFINITYSTAR_RIQ_LAMBDA", "1"))),
                   "consumer_scales": consumers, "ridge": float(os.environ.get("INFINITYSTAR_RIQ_LAMBDA", "1")),
                   "scale_ratio_bounds": (0.5, 1.5)}
        kst.format_version = vst.format_version = 5
        kst.quant_type = vst.quant_type = "riq-int2"


def _tier2_scale_for_head(st: PackedSide, head: int) -> torch.Tensor:
    """Expand one INT2 head's stored affine scale to [B,Svis,D]."""
    bucket = st.buckets.get(2)
    if bucket is None or head not in bucket["heads"]:
        raise ValueError("hierarchical residual currently requires an INT2 base")
    local = bucket["heads"].index(head)
    B, _H, _S, D = st.shape
    g, S = st.group, st.n_vis
    if st.side == "k":
        ng = int(bucket["Sp"]) // g
        scale = bucket["s"].view(
            len(bucket["heads"]), B, ng, D, 1)[local]
        return scale.permute(0, 1, 3, 2).expand(
            B, ng, g, D).reshape(B, int(bucket["Sp"]), D)[:, :S]
    ngc = D // g
    return bucket["s"].view(
        B, len(bucket["heads"]), S, ngc, 1)[:, local].expand(
            B, S, ngc, g).reshape(B, S, D)


@torch.no_grad()
def attach_hierarchical_residual(
    st: PackedSide,
    original: torch.Tensor,
    promote: torch.Tensor,
    residual_codebook: torch.Tensor,
    *,
    base_codebook: torch.Tensor | None = None,
    block_mean: torch.Tensor | None = None,
) -> None:
    """Encode a sparse 2-bit residual over promoted (head, route-block) pairs.

    Residual values are normalised by the already-resident base affine scale;
    hence the sidecar needs neither a zero-point nor another scale.  Slots are
    ordered head-major and addressed by an int16 map (``-1`` means INT2-only).
    Encoding is vectorised across all promoted cells.  The packed ABI remains
    slot-major, but no Python loop is paid per (head, block) pair.
    """
    B, H, S, D = st.shape
    block = int(st.route_block)
    nb = int(st.n_vis) // block
    if tuple(original.shape) != tuple(st.shape):
        raise ValueError("hierarchical residual original shape mismatch")
    promote = torch.as_tensor(
        promote, device=original.device, dtype=torch.bool)
    if tuple(promote.shape) != (H, nb):
        raise ValueError(
            f"promote must be [H,NB]={H, nb}, got {tuple(promote.shape)}")
    levels = torch.as_tensor(
        residual_codebook, device=original.device, dtype=torch.float32)
    if tuple(levels.shape) != (H, 4):
        raise ValueError("residual codebook must be [H,4]")
    # Re-attaching is used by warmup and calibration harnesses.  The base
    # reconstruction must never include a residual from the previous call,
    # otherwise the sidecar is silently quantized against itself.
    st.residual = None
    pairs = promote.nonzero(as_tuple=False)
    if pairs.shape[0] >= 32767:
        raise ValueError("hierarchical residual slot map exceeds int16 range")
    slot_map = torch.full(
        (H, nb), -1, device=original.device, dtype=torch.int16)
    if not pairs.numel():
        st.residual = {
            "packed": torch.empty(0, device=original.device, dtype=torch.uint8),
            "n_codes": 0, "slots": slot_map,
            "codebook": levels.contiguous(),
            "block_mean": block_mean,
        }
        return
    slot_map[pairs[:, 0], pairs[:, 1]] = torch.arange(
        pairs.shape[0], device=original.device, dtype=torch.int16)
    if (os.environ.get("INFINITYSTAR_RIQ_FUSED_RESIDUAL_ENCODE", "1") == "1"
            and original.is_cuda and original.is_contiguous()
            and block_mean is not None):
        from restar.riq.residual_fused import (
            encode_hierarchical_residual_fused,
        )
        packed = encode_hierarchical_residual_fused(
            st, original, pairs, levels,
            base_codebook=base_codebook, block_mean=block_mean)
        st.residual = {
            "packed": packed,
            "n_codes": int(pairs.shape[0] * B * block * D),
            "slots": slot_map.contiguous(),
            "codebook": levels.contiguous(),
            "block_mean": block_mean,
        }
        return
    base = decode_layer(st, codebook=base_codebook, dtype=torch.bfloat16).float()
    if block_mean is not None:
        target = block_mean.to(device=base.device).float()
        shaped = base[:, :, :nb * block].view(B, H, nb, block, D)
        shaped += (target[:, :, :nb] - shaped.mean(3)).unsqueeze(3)
    heads, blocks = pairs[:, 0].long(), pairs[:, 1].long()
    stop = nb * block
    base_blocks = base[:, :, :stop].view(B, H, nb, block, D)
    original_blocks = original[:, :, :stop].view(B, H, nb, block, D)
    # Only eight KV heads are used by InfinityStar.  Expanding their stored
    # group scale once is much cheaper than launching one indexing/quantizing
    # sequence for every selected block, and is released immediately below.
    scale_full = torch.stack(
        [_tier2_scale_for_head(st, head) for head in range(H)], dim=1)
    scale_blocks = scale_full[:, :, :stop].view(B, H, nb, block, D)
    selected_base = base_blocks[:, heads, blocks].permute(1, 0, 2, 3).float()
    selected_original = (
        original_blocks[:, heads, blocks].permute(1, 0, 2, 3).float())
    selected_scale = (
        scale_blocks[:, heads, blocks].permute(1, 0, 2, 3).float())
    norm = ((selected_original - selected_base)
            / selected_scale.clamp_min(1e-8))
    code_tensor = (
        norm[..., None]
        - levels[heads].view(-1, 1, 1, 1, 4)
    ).abs().argmin(-1).to(torch.uint8)  # [slot,B,block,D]
    st.residual = {
        "packed": pack_codes(code_tensor, 2),
        "n_codes": int(code_tensor.numel()),
        "slots": slot_map.contiguous(),
        "codebook": levels.contiguous(),
        "block_mean": block_mean,
    }


def _apply_hierarchical_residual_full(st: PackedSide, out: torch.Tensor) -> None:
    residual = st.residual
    if residual is None or int(residual["n_codes"]) == 0:
        return
    B, H, _S, D = st.shape
    block, nb = int(st.route_block), int(st.n_vis) // int(st.route_block)
    slots = residual["slots"]
    nslot = int((slots >= 0).sum())
    codes = unpack_codes(
        residual["packed"], 2, residual["n_codes"],
        (nslot, B, block, D))
    levels = residual["codebook"].float()
    prefix = out[:, :, :nb * block].view(B, H, nb, block, D)
    if st.side == "v" and residual.get("block_mean") is not None:
        target = residual["block_mean"][:, :, :nb].float()
        prefix_f = prefix.float()
        prefix_f += (target - prefix_f.mean(3)).unsqueeze(3)
        prefix.copy_(prefix_f.to(out.dtype))
    for head in range(H):
        blocks = (slots[head] >= 0).nonzero(as_tuple=False).flatten()
        if not blocks.numel():
            continue
        slot = slots[head].index_select(0, blocks).long()
        code = codes.index_select(0, slot).permute(1, 0, 2, 3)
        scale = _tier2_scale_for_head(st, head).view(
            B, nb, block, D).index_select(1, blocks).float()
        selected = prefix[:, head].index_select(1, blocks).float()
        selected += scale * levels[head][code.long()]
        target_all = (st.route_meta["k_per_batch"]
                      if st.side == "k" and st.route_meta is not None
                      else residual.get("block_mean"))
        if target_all is not None:
            target = target_all[:, head].index_select(1, blocks).float()
            selected += (target - selected.mean(2)).unsqueeze(2)
        prefix[:, head, blocks] = selected.to(out.dtype)


@torch.no_grad()
def decode_layer(st: PackedSide, codebook=None, dtype=None) -> torch.Tensor:
    """Materialize the full [B, H, S, D] history in `dtype` (default: original)."""
    B, H, S, D = st.shape
    dtype = st.orig_dtype if dtype is None else dtype
    out = torch.empty((B, H, S, D), dtype=dtype, device=st.device)
    n_vis = st.n_vis

    for bits, b in st.buckets.items():
        heads, Sp = b["heads"], b["Sp"]
        codes = unpack_codes(b["packed"], bits, b["n_codes"], b["cshape"])
        nh = len(heads)
        centered = b["kind"].endswith("-centered")
        base_kind = b["kind"].removesuffix("-centered")
        z = torch.zeros_like(b["s"]) if centered else b["z"]
        if base_kind == "riq":
            C = codebook[heads] if codebook.dim() > 1 else codebook
            deq = _riq_decode(codes, C, z, b["s"], st.group,
                               B, nh, n_vis, D, Sp, dtype)
        else:
            deq = _affine_decode(codes, z, b["s"], bits, st.side, st.group,
                               B, nh, n_vis, D, Sp, dtype)
        if centered:
            if st.route_meta is None:
                raise RuntimeError("centred RIQ Key decode requires OSR route metadata")
            nb = n_vis // st.group
            target = st.route_meta["k_per_batch"][:, heads, :nb].float()
            shaped = deq.float().view(B, nh, nb, st.group, D)
            shaped += (target - shaped.mean(3)).unsqueeze(3)
            deq = shaped.reshape(B, nh, n_vis, D).to(dtype)
        out[:, heads, :n_vis] = deq
    if st.bf16 is not None:
        out[:, st.bf16_heads, :n_vis] = st.bf16.to(dtype)
    if st.text is not None:
        out[:, :, n_vis:] = st.text.to(dtype)
    _apply_hierarchical_residual_full(st, out)
    return out


# --------------------------------------------------------------------------- #
# selected-block decode
# --------------------------------------------------------------------------- #

def _block_bytes_view(packed, bits, lead, n_blocks_axis, per_block_codes):
    """View a packed buffer as [*lead, n_blocks_axis, bytes_per_block].

    Every layout this cache uses puts a whole number of bytes in each unit of the
    axis being gathered -- a Key token-group spans g*D codes, a Value token spans
    D codes -- so the block axis is byte-addressable and a gather along it reads
    only the payload it selects. That is the property the whole partial-read path
    rests on, so it is asserted rather than assumed.
    """
    if (per_block_codes * bits) % 8:
        raise ValueError(f"block unit of {per_block_codes} codes at {bits} bits "
                         f"is not byte-aligned; partial reads would be unsafe")
    bpb = per_block_codes * bits // 8
    need = int(torch.tensor(lead).prod().item() if lead else 1) * n_blocks_axis * bpb
    return packed[:need].view(*lead, n_blocks_axis, bpb), bpb


@torch.no_grad()
def decode_blocks(st: "PackedSide", blocks, codebook=None, dtype=None):
    """Decode only the route blocks in `blocks`, reading only their payload.

    `blocks` indexes whole `st.route_block`-token blocks of the visual history.
    Returns [B, H, len(blocks) * route_block, D]. The short final block is not
    addressable here: the router never selects it (``full_blocks_of`` excludes
    it) and it stays with the dense remainder.

    The result is bit-identical to slicing `decode_layer` at the same blocks --
    every tier decodes from the same affine and the same codes, just fewer of
    them.
    """
    B, H, S, D = st.shape
    blk = st.route_block
    dtype = st.orig_dtype if dtype is None else dtype
    dev = st.device
    blocks = torch.as_tensor(blocks, dtype=torch.long, device=dev).reshape(-1)
    nb_full = st.n_vis // blk
    if blocks.numel() and (int(blocks.max()) >= nb_full or int(blocks.min()) < 0):
        raise ValueError(f"block index out of range for {nb_full} whole blocks")
    nsel = blocks.numel()
    out = torch.empty((B, H, nsel * blk, D), dtype=dtype, device=dev)
    g = st.group

    for bits, b in st.buckets.items():
        heads, Sp, nh = b["heads"], b["Sp"], len(b["heads"])
        if st.side == "k":
            # Keys group along tokens: one route block is exactly blk // g groups.
            gpb = blk // g
            if blk % g:
                raise ValueError(f"route block {blk} is not a multiple of group {g}")
            grp_idx = (blocks[:, None] * gpb
                       + torch.arange(gpb, device=dev)[None, :]).reshape(-1)
            n_grp = Sp // g
            centered = b["kind"].endswith("-centered")
            base_kind = b["kind"].removesuffix("-centered")
            if base_kind == "riq":
                # codes [H, B, n_grp, D, g]; affine [H, B, n_grp, D, 1]
                view, _ = _block_bytes_view(b["packed"], bits, [nh, B], n_grp, D * g)
                sel = view.index_select(2, grp_idx)
                codes = unpack_codes(sel.reshape(-1), bits, sel.numel() * 8 // bits,
                                     (nh, B, grp_idx.numel(), D, g))
                z = (torch.zeros_like(b["s"])
                     if centered else b["z"])
                z = z.view(nh, B, n_grp, D, 1).index_select(2, grp_idx)
                s = b["s"].view(nh, B, n_grp, D, 1).index_select(2, grp_idx)
                C = codebook[heads] if codebook.dim() > 1 else codebook
                for i, h in enumerate(heads):
                    lv = C[i].to(dev, torch.float32)
                    vals = z[i].float() + s[i].float() * lv[codes[i].long()]
                    # [B, n_sel_grp, D, g] -> [B, n_sel_grp * g, D]
                    out[:, h] = (vals.permute(0, 1, 3, 2)
                                 .reshape(B, grp_idx.numel() * g, D).to(dtype))
            else:
                # codes [B, nh, n_grp, g, D]; affine [B, nh, n_grp, 1, D]
                view, _ = _block_bytes_view(b["packed"], bits, [B, nh], n_grp, g * D)
                sel = view.index_select(2, grp_idx)
                codes = unpack_codes(sel.reshape(-1), bits, sel.numel() * 8 // bits,
                                     (B, nh, grp_idx.numel(), g, D))
                z = (torch.zeros_like(b["s"])
                     if centered else b["z"])
                mn = z.view(B, nh, n_grp, 1, D).index_select(2, grp_idx).float()
                sc = b["s"].view(B, nh, n_grp, 1, D).index_select(2, grp_idx).float()
                deq = (codes.float() * sc + mn).reshape(
                    B, nh, grp_idx.numel() * g, D)
                out[:, heads] = deq.to(dtype)
        else:
            # Values group along channels, so a route block is a token range.
            tok = (blocks[:, None] * blk
                   + torch.arange(blk, device=dev)[None, :]).reshape(-1)
            ngc = D // g
            view, _ = _block_bytes_view(b["packed"], bits, [B, nh], st.n_vis, D)
            sel = view.index_select(2, tok)
            codes = unpack_codes(sel.reshape(-1), bits, sel.numel() * 8 // bits,
                                 (B, nh, tok.numel(), ngc, g))
            mn = b["z"].view(B, nh, st.n_vis, ngc, 1).index_select(2, tok).float()
            sc = b["s"].view(B, nh, st.n_vis, ngc, 1).index_select(2, tok).float()
            out[:, heads] = (codes.float() * sc + mn).reshape(
                B, nh, tok.numel(), D).to(dtype)

    if st.bf16 is not None:
        tok = (blocks[:, None] * blk
               + torch.arange(blk, device=dev)[None, :]).reshape(-1)
        out[:, st.bf16_heads] = st.bf16.index_select(2, tok).to(dtype)
    centered_heads = [h for b in st.buckets.values()
                      if b["kind"].endswith("-centered") for h in b["heads"]]
    if centered_heads:
        if st.route_meta is None:
            raise RuntimeError("centred RIQ block decode requires OSR route metadata")
        target = st.route_meta["k_per_batch"][:, centered_heads].index_select(
            2, blocks).float()
        shaped = out[:, centered_heads].float().view(B, len(centered_heads), nsel,
                                                     blk, D)
        shaped += (target - shaped.mean(3)).unsqueeze(3)
        out[:, centered_heads] = shaped.reshape(
            B, len(centered_heads), nsel * blk, D).to(dtype)
    return out
