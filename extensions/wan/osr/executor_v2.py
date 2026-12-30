"""Wan-only strided BTHD explicit-route executor; shared SM90 sources untouched.

Same 64-token routing and fused P1 operation. Only layout, pipeline recipe and
host dispatch are specialized. Separate compiled cache prevents ABI collisions.
"""
import time
import torch
from restar_kernels.attention.preprocess import _reduce_kv

_compiled = {}
compile_records = []

def execute(q,k,v,route,*,scale=None,stages=1,shape_mode='hybrid',pooled=None,output_layout='bthd',mma_regs=128):
    import cutlass.cute as cute
    from restar_kernels.attention.common import to_cute_tensor
    from restar_kernels.attention.sm90 import make_kernel, make_dynamic_kernel
    from restar_kernels.attention.interface import _stream
    assert q.shape==k.shape==v.shape and q.shape[0]==1 and q.shape[-1]==128
    assert all(x.dtype==torch.bfloat16 and x.is_cuda and x.stride(-1)==1 for x in (q,k,v))
    assert torch.cuda.get_device_capability(q.device)==(9,0)
    assert stages in (1,2) and shape_mode in ('hybrid','static')
    b,n,h,d=q.shape;nb=(n+63)//64
    assert route.shape==(b,nb,h,(nb+31)//32) and route.dtype==torch.int32
    scale=d**-.5 if scale is None else float(scale)
    kc,vc=_reduce_kv(k,v) if pooled is None else pooled
    out=(torch.empty((b,h,n,d),device=q.device,dtype=q.dtype).transpose(1,2)
         if output_layout=='bhnd' else torch.empty(q.shape,device=q.device,dtype=q.dtype))
    th=torch.empty((b,nb,h),device=q.device,dtype=torch.float32)
    lse=torch.empty((b,n,h),device=q.device,dtype=torch.float32)
    tensors=[q,k,v,out,kc,vc,th,route,None,lse]
    args=[None if x is None else to_cute_tensor(x) for x in tensors]
    stream=_stream(q.device)
    key=(q.device.index,tuple(q.shape),tuple(k.shape),tuple(x.stride() for x in (q,k,v,out,kc,vc)),stages,shape_mode,scale,mma_regs)
    compiled=_compiled.get(key)
    if compiled is None:
        correction='zeroth' if stages==1 else 'zeroth_stage2'
        op=(make_kernel(n,1,correction,qhead_per_kvhead=1) if shape_mode=='static' else
            make_dynamic_kernel(1,correction,qhead_per_kvhead=1,
                assume_full_k_exact_blocks=n%64==0,assume_full_route_groups=nb%64==0))
        op.osr_attention_mma_regs_override=mma_regs
        ts=time.perf_counter()
        compiled=cute.compile(op,*args,scale,0,stream=stream,options='--enable-tvm-ffi')
        _compiled[key]=compiled
        compile_records.append(dict(key=str(key),seconds=time.perf_counter()-ts))
    compiled(*args,scale,0,stream=stream)
    return out
