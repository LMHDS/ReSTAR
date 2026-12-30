"""RIQ history preparation and OSR sparse attention on SM90."""
import os
import torch
from restar.riq.prepare import prepare
from restar_kernels.attention.sm90.riq_mainloop import RiqCudaMainloopSm90 as Mainloop
_compiled={}

def attention(q,kcur,vcur,route,p,scale):
    import cutlass.cute as cute
    from restar_kernels.attention.sm90.kernel import make_kernel
    from restar_kernels.attention.interface import _stream,_to_cute_tensors
    regs=int(os.environ.get('RIQ_CUDA_REGS','128'))
    B,L,HQ,D=q.shape;H=kcur.shape[1];nh,nc=p['nh'],p['nc']
    k=kcur[:,:,:nc*64].permute(0,2,1,3);v=vcur[:,:,:nc*64].permute(0,2,1,3)
    out=torch.empty_like(q,memory_format=torch.contiguous_format)
    lse=torch.empty((B,L,HQ),device=q.device,dtype=torch.float32)
    threshold=torch.empty((B,(L+63)//64,HQ),device=q.device,dtype=torch.float32)
    exactmap=torch.arange(nh+nc,device=q.device,dtype=torch.int32)[:,None].expand(-1,H).contiguous()
    tensors=[q,k,v,out,p['kc'],p['vc'],threshold,route,exactmap,lse,p['kh'],p['vh']]
    key=(regs,tuple(q.shape),tuple(q.stride()),tuple(k.shape),tuple(k.stride()),tuple(p['kh'].shape),float(scale))
    stream=_stream(q.device)
    args=_to_cute_tensors(tensors)
    if key not in _compiled:
        operator=make_kernel((nh+nc)*64,1,'zeroth',qhead_per_kvhead=HQ//H,physical_k_tokens=nc*64)
        operator.__class__=Mainloop
        operator.osr_attention_mma_regs_override=regs
        _compiled[key]=cute.compile(operator,*args,float(scale),0,stream=stream,options='--enable-tvm-ffi')
    compiled=_compiled[key]
    compiled(*args,float(scale),0,stream=stream)
    return out,lse.permute(0,2,1)

def execute(q_blhd,sources,history_route,current_route,scale):
    from restar.runtime import source_sparse_attention as ssa
    from restar.runtime.csr_builder import concat_packed_group_routes
    k,v=sources.k_visual,sources.v_visual;nc=current_route.kv_len
    route=concat_packed_group_routes(history_route,current_route,source='visual')
    packed=ssa._expanded_osr_route(route,q_blhd.shape[0])
    p=prepare(k,v,sources.k_current,sources.v_current,nc,ssa._packed_codebook(k))
    out,lse=attention(q_blhd,sources.k_current,sources.v_current,packed,p,scale)
    dense_k=[];dense_v=[]
    if k.text is not None and k.text.shape[2]:dense_k.append(k.text);dense_v.append(v.text)
    if sources.k_text is not None and sources.k_text.shape[2]:dense_k.append(sources.k_text);dense_v.append(sources.v_text)
    if sources.k_current.shape[2]>nc:dense_k.append(sources.k_current[:,:,nc:]);dense_v.append(sources.v_current[:,:,nc:])
    if dense_k:
        kc=torch.cat(dense_k,2).permute(0,2,1,3);vc=torch.cat(dense_v,2).permute(0,2,1,3)
        o,l=ssa._dense_branch(q_blhd,kc,vc,scale)
        ssa._merge_attention_states_in_place(out,lse,o,l)
    return out
