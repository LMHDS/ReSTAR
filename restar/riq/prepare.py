"""Decode history once; leave current BF16 in its native allocation."""
import torch
from restar.riq.fused_dequant import decode_history_current_pair
import triton as tr
import triton.language as tl


@tr.jit
def _prepare_current(K,V,KC,VC,H:tl.constexpr,NH:tl.constexpr,NC:tl.constexpr,
                     KB:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,
                     VB:tl.constexpr,VH:tl.constexpr,VT:tl.constexpr):
    nb=tl.program_id(0);bh=tl.program_id(1);b=bh//H;h=bh%H
    t=nb*64+tl.arange(0,64);d=tl.arange(0,128)
    k=tl.load(K+b*KB+h*KH+t[:,None]*KT+d[None,:])
    v=tl.load(V+b*VB+h*VH+t[:,None]*VT+d[None,:])
    dst=((b*(NH+NC)+NH+nb)*H+h)*128+d
    tl.store(KC+dst,tl.sum(k,0)/64)
    tl.store(VC+dst,tl.sum(v,0))



def prepare(k,v,kcur,vcur,nc,book):
    B,H,_,D=kcur.shape
    assert D==128 and nc>0 and nc%64==0 and k.n_vis>0 and k.n_vis%64==0
    assert kcur.dtype==vcur.dtype==torch.bfloat16
    assert kcur.shape==vcur.shape and kcur.stride(-1)==vcur.stride(-1)==1
    nh=k.n_vis//64;nc=nc//64
    kh,vh,kch,vch=decode_history_current_pair(k,v,kcur,vcur,0,codebook=book,full_pooled=True)
    kc=torch.empty((B,nh+nc,H,D),device=kcur.device,dtype=kcur.dtype);vc=torch.empty_like(kc)
    kc[:,:nh].copy_(kch);vc[:,:nh].copy_(vch)
    if nc:_prepare_current[(nc,B*H)](kcur,vcur,kc,vc,H,nh,nc,*kcur.stride()[:3],*vcur.stride()[:3],num_warps=4)
    return dict(kh=kh,vh=vh,kc=kc,vc=vc,nh=nh,nc=nc)
