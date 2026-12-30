"""Encode V around the shared OSR block mean, using the existing packed ABI.

No training or future queries. The caller passes original BF16 block means.
The existing decoder restores these means and optionally the residual RMS.
The subtraction and INT2 fit share one kernel; no residual tensor is stored.
"""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice

@tr.jit
def _assign(y):
    return (y>.5).to(tl.int32)+(y>1.5).to(tl.int32)+(y>2.5).to(tl.int32)

@tr.jit
def _encode(X,M,C,Z,SCALE,N:tl.constexpr,SEQ:tl.constexpr,D:tl.constexpr,
            NB:tl.constexpr,R:tl.constexpr,ITERS:tl.constexpr,CENTER:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R);cc=tl.arange(0,64)
    x=tl.load(X+row[:,None]*64+cc[None,:],row[:,None]<N,other=0).to(tl.float32)
    if CENTER:
        channel=(row%(D//64))[:,None]*64+cc[None,:]
        token=(row//(D//64))%SEQ;bh=row//(SEQ*(D//64))
        mo=((bh*NB+token//64)*D)[:,None]+channel
        mean=tl.load(M+mo,row[:,None]<N,other=0).to(tl.float32)
        x=(x-mean).to(tl.bfloat16).to(tl.float32)
    z=tl.min(x,1);span=tl.maximum(tl.max(x,1)-z,1.e-8);s=tl.div_rn(span,3.)
    mx=tl.sum(x,1)/64.
    for _ in range(ITERS):
        c=_assign(tl.div_rn(x-z[:,None],s[:,None])).to(tl.float32)
        mc=tl.sum(c,1)/64.;cov=tl.sum(x*c,1)/64.-mx*mc;var=tl.sum(c*c,1)/64.-mc*mc
        sn=tl.div_rn(cov,tl.maximum(var,1.e-8));ok=(var>1.e-8)&(tl.abs(sn)>1.e-8)
        z=tl.where(ok,mx-sn*mc,z);s=tl.where(ok,sn,s)
    z=z.to(tl.float16).to(tl.float32);s=tl.maximum(s.to(tl.float16).to(tl.float32),2.**-24)
    if ITERS:c=_assign(tl.div_rn(x-z[:,None],s[:,None]))
    else:c=tl.minimum(3,tl.maximum(0,libdevice.nearbyint(tl.div_rn(x-z[:,None],s[:,None])))).to(tl.int32)
    tl.store(C+row[:,None]*64+cc[None,:],c,row[:,None]<N);tl.store(Z+row,z,row<N);tl.store(SCALE+row,s,row<N)

def encode_v(x,mean,iters=3,center=True):
    assert x.is_cuda and x.dtype==torch.bfloat16 and x.is_contiguous()
    B,H,S,D=x.shape;assert S%64==0 and D%64==0
    assert mean.shape==(B,H,S//64,D) and mean.dtype==torch.bfloat16
    mean=mean.contiguous();codes=torch.empty((B,H,S,D//64,64),device=x.device,dtype=torch.uint8)
    z=torch.empty((B,H,S,D//64,1),device=x.device,dtype=torch.float16);scale=torch.empty_like(z)
    nr=x.numel()//64
    _encode[(tr.cdiv(nr,4),)](x,mean,codes,z,scale,nr,S,D,S//64,4,iters,center,num_warps=4,enable_fp_fusion=False)
    return codes,z,scale,S


"""Write-time K scale fit, one 64-token × 64-key-channel tile per Triton program.

No new persistent fields. The existing INT2 codes are read directly in packed
form; no full decoded K/V residual or Gram tensor is materialized in HBM.
Requires the mean-centered all-INT2 K cache and the fixed equally spaced levels.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _fit(K,V,C,S,O,B:tl.constexpr,H:tl.constexpr,NB:tl.constexpr,
         KB:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,KD:tl.constexpr,
         VB:tl.constexpr,VH:tl.constexpr,VT:tl.constexpr,VD:tl.constexpr,
         RIDGE:tl.constexpr):
    pid=tl.program_id(0)//2;half=tl.program_id(0)%2;nb=pid%NB;h=pid//NB%H;b=pid//(NB*H)
    rr=tl.arange(0,64);cc=tl.arange(0,64)+half*64;vc=tl.arange(0,128)
    x=tl.load(K+b*KB+h*KH+(nb*64+rr[:,None])*KT+cc[None,:]*KD).to(tl.float32)
    y=tl.load(V+b*VB+h*VH+(nb*64+rr[:,None])*VT+vc[None,:]*VD).to(tl.float32)
    x=x-tl.sum(x,axis=0)[None,:]/64.;y=y-tl.sum(y,axis=0)[None,:]/64.
    index=(((h*B+b)*NB+nb)*128+cc[None,:])*64+rr[:,None]
    bits=tl.load(C+index//4).to(tl.int32)
    t=((bits>>((index%4)*2))&3).to(tl.float32)
    t=t-tl.sum(t,axis=0)[None,:]/64.
    sidx=((h*B+b)*NB+nb)*128+cc
    old=tl.load(S+sidx).to(tl.float32)
    # Normalize before FP16 products; accumulate matrix products in FP32.
    # This avoids extreme raw scales and is checked against the FP32 reference.
    x=x/tl.maximum(old[None,:]/4.,1.e-12)
    norm=tl.maximum(tl.sum(tl.sum(y*y,axis=0),axis=0)/64.,1.e-12)
    yn=(y*tl.rsqrt(norm)).to(tl.float16)
    gram=tl.dot(yn,tl.trans(yn))
    wt=tl.dot(gram.to(tl.float16),t.to(tl.float16))+RIDGE*t
    wx=tl.dot(gram.to(tl.float16),x.to(tl.float16))+RIDGE*x
    ratio=tl.sum(t*wx,axis=0)/tl.maximum(tl.sum(t*wt,axis=0),1.e-12)
    result=old*tl.minimum(1.5,tl.maximum(.5,ratio))
    tl.store(O+sidx,result)

@torch.no_grad()
def fit_k_scales(ks,k,v,ridge=1.):
    assert ks.side=='k' and set(ks.tiers)=={2}
    bucket=ks.buckets[2];assert bucket['kind']=='riq-centered'
    B,H,S,D=k.shape;n=ks.n_vis;assert D==128 and n%64==0 and H==len(bucket['heads']) and v.shape==k.shape
    old=bucket['s'];out=torch.empty_like(old)
    _fit[(2*B*H*(n//64),)](k,v,bucket['packed'],old,out,B,H,n//64,*k.stride(),*v.stride(),ridge,num_warps=4,num_stages=1)
    return out
