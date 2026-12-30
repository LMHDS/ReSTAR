"""Check the SM90 Wan implementation on synthetic inputs with a partial tail."""
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from extensions.wan.runtime import configure_attention

@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    configure_attention('wan','sm90')
    from extensions.wan.osr import selector_v1 as old,selector_v2 as new
    from extensions.wan.osr.executor_v2 import execute
    from extensions.wan.adapter import WanAttention
    from extensions.wan import operator
    from restar_kernels.attention import restar_attention
    q, k, v = [torch.randn((1, 4091, 4, 128), device='cuda', dtype=torch.bfloat16) for _ in range(3)]
    q1,k1,v1=[x.transpose(1,2).contiguous().transpose(1,2) for x in (q,k,v)]
    s0=old.prepare(q,k,v);s1=new.prepare(q1,k1,v1,pool_warps=8,query_warps=8)
    for name in ('km','vm','w','u','lam','qm','qv','qa'):assert torch.equal(s0[name],s1[name]),name
    route=old.route_prepared(q,s0,.3013875)
    ref=restar_attention(q,k,v,route=route)
    out=execute(q1,k1,v1,route,mma_regs=160)
    assert torch.equal(ref,out),'Fixed-route kernel output changed'
    newroute=new.route_prepared(q1,s1,.3013875)
    newout=new.attention(q1,k1,v1,.3013875,pool_warps=8,query_warps=8)
    rel=float((newout.float()-ref.float()).norm()/ref.float().norm())
    disagreement=float((operator.unpack(route,q.shape[1])!=operator.unpack(newroute,q.shape[1])).float().mean())
    assert rel<.0002 and disagreement<.00001,(rel,disagreement)
    legacy=WanAttention(expected_tokens=q.shape[1]);assert legacy._sparse is operator.sparse
    v1hook=WanAttention(expected_tokens=q.shape[1],osr_implementation='wan-b1-sm90-v1')
    assert v1hook.osr_implementation=='wan-b1-sm90-v1'
    hook=WanAttention(expected_tokens=q.shape[1],dense_steps=8,dense_layers=[0],osr_implementation='wan-b1-sm90-v2')
    hook.layers=40;sentinel=object();baseline=lambda *args,**kwargs:sentinel
    hook.calls=0;assert hook._attention(baseline,q1,k1,v1) is sentinel
    hook.calls=640;assert hook._attention(baseline,q1,k1,v1) is sentinel
    hook.calls=641;got=hook._attention(baseline,q1,k1,v1)
    assert got.shape==q.shape and got.is_contiguous() and hook.sparse_calls==1
    for bad in (q.repeat(2,1,1,1),q.float(),q.cpu(),q[...,::2]):
        try:new.prepare(bad,bad,bad)
        except ValueError:pass
        else:raise AssertionError('Unsupported input accepted')
    result=dict(fixed_route_bitwise_equal=True,selector_means_and_query_statistics_bitwise_equal=True,
        route_disagreement=disagreement,output_relative_l2=rel,legacy_default_and_v1_preserved=True,
        dense_step_layer_guards_preserved=True,unsupported_input_guards=True,
        imported_kernel=str(Path(sys.modules['restar_kernels.attention'].__file__).resolve()))
    if a.output:a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
