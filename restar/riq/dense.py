"""RIQ dequantization directly into the existing dense attention KV layout.

The quantizer, reduction geometry, operation order and attention backend are
unchanged. A padded physical text capacity makes the decoder independent of
text length; only the logical prefix is attended. No decoded KV persists between calls. Unsupported inputs use the
standard fallback selected by the attention dispatcher.
"""
import torch
import triton
import triton.language as tl
from restar.riq.staging import _riq_v_pair_decode_kernel, _riq_k_stage_kernel


@triton.jit(do_not_specialize=['TEXT', 'KTB', 'KTH', 'KTS', 'VTB', 'VTH', 'VTS', 'KXB', 'KXH', 'KXS', 'VXB', 'VXH', 'VXS', 'KCB', 'KCH', 'KCS', 'VCB', 'VCH', 'VCS'])
def _copy_context(KTail, VTail, KText, VText, KCur, VCur, KO, VO,
                  H: tl.constexpr, S: tl.constexpr, TAIL: tl.constexpr,
                  TEXT, CUR: tl.constexpr, TEXT_CAP: tl.constexpr,
                  KTB, KTH, KTS,
                  VTB, VTH, VTS,
                  KXB, KXH, KXS,
                  VXB, VXH, VXS,
                  KCB, KCH, KCS,
                  VCB, VCH, VCS,
                  BLOCK: tl.constexpr):
    bh=tl.program_id(1); b=bh//H; h=bh%H
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    t=i//128; d=i%128
    m=t<TAIL+TEXT+CUR
    kt=tl.load(KTail+b*KTB+h*KTH+t*KTS+d, m & (t<TAIL), 0)
    vt=tl.load(VTail+b*VTB+h*VTH+t*VTS+d, m & (t<TAIL), 0)
    x=t-TAIL
    kx=tl.load(KText+b*KXB+h*KXH+x*KXS+d, m & (x>=0) & (x<TEXT), 0)
    vx=tl.load(VText+b*VXB+h*VXH+x*VXS+d, m & (x>=0) & (x<TEXT), 0)
    c=x-TEXT
    kc=tl.load(KCur+b*KCB+h*KCH+c*KCS+d, m & (c>=0), 0)
    vc=tl.load(VCur+b*VCB+h*VCH+c*VCS+d, m & (c>=0), 0)
    k=tl.where(t<TAIL,kt,tl.where(x<TEXT,kx,kc))
    v=tl.where(t<TAIL,vt,tl.where(x<TEXT,vx,vc))
    off=bh*(S+TAIL+TEXT_CAP+CUR)*128+(S+t)*128+d
    tl.store(KO+off,k,m); tl.store(VO+off,v,m)


def materialize(sources):
    k,v=sources.k_visual,sources.v_visual
    B,H,SH,D=k.shape; S=k.n_vis
    C=0 if sources.k_current is None else sources.k_current.shape[2]
    X=0 if sources.k_text is None else sources.k_text.shape[2]
    logical_total=SH+X+C
    text_cap=max(512,triton.next_power_of_2(max(1,X)))
    total=SH+text_cap+C
    ko=torch.empty((B,H,total,D),device=k.device,dtype=torch.bfloat16)
    vo=torch.empty_like(ko)
    from restar.runtime.source_sparse_attention import _packed_codebook
    book=_packed_codebook(k)
    kb,vb=k.buckets[2],v.buckets[2]
    meta=k.route_meta
    km=meta['k_per_batch'];vm=meta['v_per_batch'];vr=meta['v_rms_per_batch']
    # Dummy pointers are compile-time dead for this strictly gated specialization.
    p=kb['packed'];f=kb['s']
    _riq_v_pair_decode_kernel[(S//64,1,B*H)](
        kb['packed'],kb['z'],kb['s'],f,
        vb['packed'],vb['z'],vb['s'],f,book,
        p,p,f,p,p,f,km,vm,vr,ko,vo,0,0,0,
        S=S,S_TOTAL=total,NB=S//64,K_NH=H,V_NH=H,K_SP=S,V_SP=S,
        B=B,H=H,D=D,GROUP=64,K_BITS=2,V_BITS=2,K_MODE=3,V_MODE=1,
        K_RESIDUAL=False,V_RESIDUAL=False,PRESERVE_V_MEAN=True,
        PRESERVE_V_RMS=True,OUT_BTHD=False,BLOCK_S=64,BLOCK_D=128,
        ALL_HEADS=True,FULL_POOLED=False,num_warps=8)
    _riq_k_stage_kernel[(S//64,B*H)](
        kb['packed'],kb['s'],km,ko,book,ko,f,
        S=S,C=0,B=B,H=H,SB=0,SH=0,SS=0,FULL=False,
        OUT_BTHD=False,EXTRA_TAIL=total-S,num_warps=4)
    vals=[k.text,v.text,sources.k_text,sources.v_text,sources.k_current,sources.v_current]
    strides=[];ptrs=[]
    for a in vals:
        ptrs.append(ko if a is None else a)
        strides.extend((0,0,0) if a is None else a.stride()[:3])
    if logical_total>S:
        _copy_context[(triton.cdiv((logical_total-S)*128,1024),B*H)](
            *ptrs,ko,vo,H,S,SH-S,X,C,text_cap,*strides,BLOCK=1024,num_warps=4)
    return ko[:,:,:logical_total],vo[:,:,:logical_total]


def eligible(sources):
    from restar.riq.fused_dequant import _riq_staging_eligible
    k,v=sources.k_visual,sources.v_visual
    if not _riq_staging_eligible(k,v):return False
    if k.residual is not None or v.residual is not None:return False
    if k.orig_dtype!=torch.bfloat16 or k.n_vis<=0:return False
    if torch.cuda.get_device_capability(k.device)!=(9,0):return False
    if not all(k.route_meta[x].is_contiguous() for x in ('k_per_batch','v_per_batch','v_rms_per_batch')):return False
    for a in [k.text,v.text,sources.k_text,sources.v_text,sources.k_current,sources.v_current]:
        if a is not None and (a.dtype!=torch.bfloat16 or a.stride(-1)!=1):return False
    return True


def execute(q_blhd,sources,scale,action):
    from restar.runtime import source_sparse_attention as ssa
    k,v=materialize(sources)
    out,_=ssa._dense_branch(q_blhd,k.permute(0,2,1,3),v.permute(0,2,1,3),
                            scale,query_chunk=action.query_chunk)
    return out
