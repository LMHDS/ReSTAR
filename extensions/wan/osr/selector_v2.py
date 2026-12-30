"""Opt-in Wan OSR implementation wan-b1-sm90-v2; algorithm remains OSR 1.0.

Independent of the InfinityStar dispatcher. Fixed single-source B=1,
MHA, D128, B64, P1, residual RMS max-channel histogram admission. Both global
and eligible-full-block conditional constraints are retained. No CFG sharing,
P2, temporal caching, RIQ, or change to the selected-token budget.
"""
from __future__ import annotations
import math
import torch
import triton
import triton.language as tl
from .executor_v2 import execute
from restar_kernels.attention.output_risk_dispersion import _factorized_lower_lse_kernel
from restar_kernels.attention.cuda_histogram import fused_factorized_dispersion_maxchannel_route

IMPLEMENTATION_VERSION = "wan-b1-sm90-v2"
METHOD_VERSION = "1.0"
# Rank-1 reduction is copied from the frozen 1.0 pool; shared sources stay untouched.
_static = {}

@triton.jit
def _wan_pool_kernel(
    k, v, k_mean_out, v_mean_out, w_out, u_out, lam_out, kc_out, vc_out,
    tokens,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    B: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    NB, BLOCK: tl.constexpr, FUSE_POOL: tl.constexpr,
):
    """Pool CFG batches and build the exact rank-1 summary without dk/dv.

    NB and tensor strides are runtime values on purpose. Prompt-dependent text
    lengths and allocator-dependent cache layouts used to create new Triton
    specializations during measured inference (two ~0.9 s JIT stalls in a
    three-prompt H200 run), even though they only affect addressing. B/H/D and
    BLOCK remain compile-time constants, preserving the reduction structure.
    """
    block = tl.program_id(0)
    head = tl.program_id(1)
    rows = tl.arange(0, BLOCK)
    dims = tl.arange(0, D)
    token = block * BLOCK + rows
    valid = token < tokens
    count_one = tl.sum(valid.to(tl.float32), axis=0)
    count = count_one * B

    k_sum = tl.zeros((D,), tl.float32)
    v_sum = tl.zeros((D,), tl.float32)
    for batch in tl.static_range(0, B):
        ko = (batch * stride_kb + head * stride_kh
              + token[:, None] * stride_kt + dims[None, :] * stride_kd)
        vo = (batch * stride_vb + head * stride_vh
              + token[:, None] * stride_vt + dims[None, :] * stride_vd)
        kval = tl.load(k + ko, mask=valid[:, None], other=0.0).to(tl.float32)
        vval = tl.load(v + vo, mask=valid[:, None], other=0.0).to(tl.float32)
        k_sum += tl.sum(kval, axis=0)
        v_sum += tl.sum(vval, axis=0)
    k_mean = k_sum / count
    v_mean = v_sum / count
    if FUSE_POOL:
        eo=(block*H+head)*D+dims
        # Preserve the executor's BF16 sum rounding before K division.
        tl.store(kc_out+eo, tl.sum(kval.to(tl.bfloat16),axis=0)/count)
        tl.store(vc_out+eo, tl.sum(vval.to(tl.bfloat16),axis=0))


    # Same deterministic seed as rank1_block_moments: CFG batch 0, token 0.
    first_token = block * BLOCK
    first_offsets = (head * stride_kh + first_token * stride_kt
                     + dims * stride_kd)
    initial = tl.load(k + first_offsets).to(tl.float32) - k_mean
    initial /= tl.sqrt(tl.sum(initial * initial, axis=0) + 1.0e-12)

    power = tl.zeros((D,), tl.float32)
    for batch in tl.static_range(0, B):
        ko = (batch * stride_kb + head * stride_kh
              + token[:, None] * stride_kt + dims[None, :] * stride_kd)
        kval = tl.load(k + ko, mask=valid[:, None], other=0.0).to(tl.float32)
        dk = tl.where(valid[:, None], kval - k_mean[None, :], 0.0)
        projection = tl.sum(dk * initial[None, :], axis=1)
        power += tl.sum(dk * projection[:, None], axis=0)
    power /= count
    power /= tl.sqrt(tl.sum(power * power, axis=0) + 1.0e-12)

    eigenvalue = tl.zeros((), tl.float32)
    action = tl.zeros((D,), tl.float32)
    for batch in tl.static_range(0, B):
        ko = (batch * stride_kb + head * stride_kh
              + token[:, None] * stride_kt + dims[None, :] * stride_kd)
        vo = (batch * stride_vb + head * stride_vh
              + token[:, None] * stride_vt + dims[None, :] * stride_vd)
        kval = tl.load(k + ko, mask=valid[:, None], other=0.0).to(tl.float32)
        vval = tl.load(v + vo, mask=valid[:, None], other=0.0).to(tl.float32)
        dk = tl.where(valid[:, None], kval - k_mean[None, :], 0.0)
        dv = tl.where(valid[:, None], vval - v_mean[None, :], 0.0)
        projection = tl.sum(dk * power[None, :], axis=1)
        eigenvalue += tl.sum(projection * projection, axis=0)
        action += tl.sum(dv * projection[:, None], axis=0)
    eigenvalue /= count
    action /= count

    out = (head * NB + block) * D + dims
    # `_pool_source` historically performs the reduction in BF16 and casts the
    # stored summary to FP32 afterwards. Preserve that route-defining rounding
    # while retaining FP32 means internally for the moment calculation.
    tl.store(k_mean_out + out, k_mean.to(tl.bfloat16))
    tl.store(v_mean_out + out, v_mean.to(tl.bfloat16))
    tl.store(w_out + out, power)
    tl.store(u_out + out, action)
    tl.store(lam_out + head * NB + block, eigenvalue)


@triton.jit
def _wan_query_kernel(q, qm, qv, qa, tokens, QT, QH, NB:tl.constexpr,H:tl.constexpr,D:tl.constexpr):
    block=tl.program_id(0);head=tl.program_id(1)
    t=block*64+tl.arange(0,64);d=tl.arange(0,D)
    valid=t<tokens
    x=tl.load(q+t[:,None]*QT+head*QH+d[None,:],valid[:,None],0).to(tl.float32)
    count=tl.sum(valid.to(tl.float32),0)
    mean=tl.sum(x,0)/count
    second=tl.sum(x*x,0)/count
    var=tl.maximum(second-mean*mean,0.)
    off=(head*NB+block)*D+d
    tl.store(qm+off,mean);tl.store(qv+off,var)
    tl.store(qa+(head*NB+block)*(D+8)+d,mean)
    a=tl.arange(0,8)
    tl.store(qa+(head*NB+block)*(D+8)+D+a,tl.where(a==0,1.,0.))

@triton.jit
def _wan_context_kernel(km,vm,w,ka,va,mat,sq,logs,
                        NB:tl.constexpr,H:tl.constexpr,D:tl.constexpr,SCALE:tl.constexpr):
    b=tl.program_id(0);h=tl.program_id(1);d=tl.arange(0,D)
    off=(h*NB+b)*D+d
    k=tl.load(km+off).to(tl.bfloat16).to(tl.float32)
    v=tl.load(vm+off).to(tl.bfloat16)
    ww=tl.load(w+off).to(tl.bfloat16).to(tl.float32)
    aug=(h*NB+b)*(D+8)+d
    tl.store(ka+aug,k);tl.store(va+aug,v)
    a=tl.arange(0,8);bias=tl.load(logs+b)/SCALE
    tl.store(ka+(h*NB+b)*(D+8)+D+a,tl.where(a==0,bias,0.))
    tl.store(va+(h*NB+b)*(D+8)+D+a,0.)
    mo=(h*D+d)*(2*NB)+b
    tl.store(mat+mo,k);tl.store(mat+mo+NB,ww)
    tl.store(sq+mo,k*k);tl.store(sq+mo+NB,ww*ww)

@triton.jit
def _wan_anchor_norm_kernel(a,b,out,as1,as2,bs1,bs2,NB:tl.constexpr,D:tl.constexpr):
    r=tl.program_id(0);d=tl.arange(0,D)
    h=r//NB;t=r%NB
    x=tl.load(a+h*as1+t*as2+d).to(tl.float32)
    y=tl.load(b+h*bs1+t*bs2+d).to(tl.float32)
    tl.store(out+2*r,tl.maximum(tl.sqrt(tl.sum(x*x,0)),1e-6))
    tl.store(out+2*r+1,tl.maximum(tl.sqrt(tl.sum(y*y,0)),1e-6))

def _metadata(n,device):
    key=(n,device)
    if key not in _static:
        nb=triton.cdiv(n,64);words=triton.cdiv(nb,32)
        counts=torch.full((nb,),64.,device=device);counts[-1]=n-(nb-1)*64
        logs=counts.log()
        owners=torch.ones((nb,),device=device,dtype=torch.int32)
        if n%64: owners[-1]=0
        bits=[0]*words
        for i in {0,*([nb-1] if n%64 else [])}:bits[i//32]|=1<<(i%32)
        bits=[v if v<2**31 else v-2**32 for v in bits]
        force=torch.tensor(bits,device=device,dtype=torch.int32).view(1,1,1,words)
        _static[key]=(logs,owners,force)
    return _static[key]

def _check(q,k,v):
    if q.ndim!=4 or q.shape!=k.shape or q.shape!=v.shape:
        raise ValueError('Wan v1 requires identical square BTHD Q/K/V')
    if q.shape[0]!=1 or q.shape[-1]!=128 or q.shape[1]<64:
        raise ValueError('Wan v1 supports only B=1, MHA, D128, T>=64; no GQA/CFG batching')
    if any(x.dtype!=torch.bfloat16 or x.device!=q.device or not x.is_cuda or x.stride(-1)!=1 for x in (q,k,v)):
        raise ValueError('Wan v1 requires unit-feature-stride CUDA BF16 inputs on the same device')
    if torch.cuda.get_device_capability(q.device)!=(9,0):
        raise ValueError('Wan v1 is validated only for SM90; InfinityStar SM120 is separate')

def prepare(q,k,v,*,pool_warps=8,query_warps=8,fuse_pool=False):
    _check(q,k,v)
    if fuse_pool:
        raise ValueError('Fused P1 pool failed BF16 parity validation; use the original reducer')
    _,n,h,d=q.shape;nb=triton.cdiv(n,64)
    km=torch.empty((h,nb,d),device=q.device,dtype=torch.float32)
    vm=torch.empty_like(km);w=torch.empty_like(km);u=torch.empty_like(km)
    lam=torch.empty((1,h,nb),device=q.device,dtype=torch.float32)
    kc=torch.empty((1,nb,h,d),device=q.device,dtype=torch.bfloat16);vc=torch.empty_like(kc)
    kb=k.transpose(1,2);vb=v.transpose(1,2)
    _wan_pool_kernel[(nb,h)](kb,vb,km,vm,w,u,lam,kc,vc,n,
        *kb.stride(),*vb.stride(),B=1,H=h,D=d,NB=nb,BLOCK=64,FUSE_POOL=fuse_pool,num_warps=pool_warps,num_stages=1)
    qm=torch.empty((1,h,nb,d),device=q.device,dtype=torch.bfloat16);qv=torch.empty_like(qm)
    qa=torch.empty((1,h,nb,d+8),device=q.device,dtype=torch.bfloat16)
    _wan_query_kernel[(nb,h)](q,qm,qv,qa,n,q.stride(1),q.stride(2),NB=nb,H=h,D=d,num_warps=query_warps,num_stages=1)
    return dict(km=km,vm=vm,w=w,u=u,lam=lam,qm=qm,qv=qv,qa=qa,pooled=(kc,vc) if fuse_pool else None)

def route_prepared(q,state,tau,scale=None):
    if not math.isfinite(float(tau)) or tau<0:raise ValueError('tau must be finite and nonnegative')
    scale=128**-.5 if scale is None else float(scale)
    if not math.isfinite(scale) or scale<=0:raise ValueError('scale must be positive and finite')
    _,n,h,d=q.shape;nb=triton.cdiv(n,64);full=n//64;rows=h*nb
    logs,owners,force=_metadata(n,q.device)
    ka=torch.empty((1,h,nb,d+8),device=q.device,dtype=torch.bfloat16);va=torch.empty_like(ka)
    mat=torch.empty((1,h,d,2*nb),device=q.device,dtype=torch.bfloat16);sq=torch.empty_like(mat)
    _wan_context_kernel[(nb,h)](state['km'],state['vm'],state['w'],ka,va,mat,sq,logs,
        NB=nb,H=h,D=d,SCALE=scale,num_warps=4,num_stages=1)
    def anchor(k,v):
        return torch.ops.aten._scaled_dot_product_flash_attention(state['qa'],k,v,0.,False,False,scale=scale)[0]
    ag=anchor(ka,va)
    ac=ag if full==nb else anchor(ka[...,:full,:],va[...,:full,:])
    norms=torch.empty((rows,2),device=q.device,dtype=torch.float32)
    _wan_anchor_norm_kernel[(rows,)](ag,ac,norms,ag.stride(1),ag.stride(2),ac.stride(1),ac.stride(2),NB=nb,D=d,num_warps=4)
    cm=state['qm']@mat;cv=state['qv']@sq
    lse=torch.empty((rows,2),device=q.device,dtype=torch.float32)
    _factorized_lower_lse_kernel[(rows*2,)](cm,cv,logs,owners,lse,scale,.5,
        ROWS=rows,N=nb,C=2,BLOCK_N=128,USE_DISPERSION=True,num_warps=4,num_stages=1)
    un=state['u'].norm(dim=-1).unsqueeze(0)
    packed=fused_factorized_dispersion_maxchannel_route(cm,cv,lse,norms,un,state['lam'],logs,owners,
        scale=scale,tau=float(tau),kappa_logit=.5,mass_guard_gamma=.3,query_blocks=nb,heads=h,
        factorized_rows=2,use_dispersion=True)
    route=(packed|force).contiguous()
    return route

def attention(q,k,v,tau,scale=None,*,pool_warps=8,query_warps=8,stages=1,shape_mode="hybrid",fuse_pool=False,mma_regs=160):
    state=prepare(q,k,v,pool_warps=pool_warps,query_warps=query_warps,fuse_pool=fuse_pool)
    route=route_prepared(q,state,tau,scale)
    out=execute(q,k,v,route,scale=scale,stages=stages,shape_mode=shape_mode,pooled=state["pooled"],mma_regs=mma_regs)
    return out
