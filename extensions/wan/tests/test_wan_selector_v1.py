"""Check the SM90 Wan implementation on synthetic inputs with a partial tail."""
import argparse,json,sys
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
    from extensions.wan import operator as old
    from extensions.wan.osr import selector_v1 as new
    q, k, v = [torch.randn((1, 4091, 4, 128), device='cuda', dtype=torch.bfloat16) for _ in range(3)]
    r0=old.make_route(q,k,v,.3013875);r1=new.make_route(q,k,v,.3013875);r2=old.make_route(q,k,v,.3013875)
    masks=[old.unpack(r,q.shape[1]) for r in (r0,r1,r2)]
    delta=float((masks[0]!=masks[1]).float().mean());repeat=float((masks[0]!=masks[2]).float().mean())
    assert delta<=max(1e-4,repeat*3)
    out=old.sparse(q,k,v,'osr',.3013875);out_new=new.attention(q,k,v,.3013875)
    error=float((out.float()-out_new.float()).norm()/out.float().norm())
    assert error<.002
    for bad in (q.repeat(2,1,1,1),q.float(),q[...,::2],q.cpu()):
        try:new.prepare(bad,bad,bad)
        except ValueError:pass
        else:raise AssertionError('Unsupported input was silently accepted')
    from restar_kernels.attention.output_risk_long import prepare_flash_residual_context
    state=new.prepare(q,k,v)
    actual_mat,_,actual_norms,_,_,_=new._anchor_context(q,state,128**-.5)
    counts=torch.full((state['km'].shape[1],),64.,device=q.device)
    counts[-1]=q.shape[1]-(len(counts)-1)*64
    ka,va,mat=prepare_flash_residual_context(state['km'].to(torch.bfloat16).unsqueeze(0),
        state['vm'].unsqueeze(0),state['w'].to(torch.bfloat16).unsqueeze(0),counts.log(),scale=128**-.5)
    assert torch.equal(actual_mat,mat)
    def an(kc,vc):
        z=torch.ops.aten._scaled_dot_product_flash_attention(state['qa'],kc,vc,0.,False,False,scale=128**-.5)[0]
        return z[...,:128].float().norm(dim=-1).clamp_min(1e-6)
    full=q.shape[1]//64
    ka1,va1,_=prepare_flash_residual_context(state['km'][:,:full].to(torch.bfloat16).unsqueeze(0),
        state['vm'][:,:full].unsqueeze(0),state['w'][:,:full].to(torch.bfloat16).unsqueeze(0),counts[:full].log(),scale=128**-.5)
    norms=torch.stack([an(ka,va),an(ka1,va1)],-1).reshape(-1,2)
    norm_error=float((norms-actual_norms).norm()/norms.norm())
    assert norm_error<5e-7
    from extensions.wan.adapter import WanAttention
    legacy=WanAttention(expected_tokens=q.shape[1])
    assert legacy.osr_implementation=='legacy' and legacy._sparse is old.sparse
    hook=WanAttention(expected_tokens=q.shape[1],dense_steps=8,dense_layers=[0],
                      osr_implementation='wan-b1-sm90-v1')
    hook.layers=40;marker=object()
    original=lambda *args,**kwargs:marker
    hook.calls=0;assert hook._attention(original,q,k,v) is marker
    hook.calls=8*80;assert hook._attention(original,q,k,v) is marker
    hook.calls=8*80+1;result_fast=hook._attention(original,q,k,v)
    assert result_fast.shape==q.shape and hook.sparse_calls==1
    result=dict(context_matrix_bitwise_equal=True,anchor_norm_relative_l2=norm_error,legacy_default_and_dense_guards_preserved=True,implementation=new.IMPLEMENTATION_VERSION,method=new.METHOD_VERSION,shape=list(q.shape),
        route_disagreement=delta,legacy_repeat_disagreement=repeat,output_relative_l2=error,
        output_bitwise_equal=bool(torch.equal(out,out_new)),unsupported_input_guards=True,
        imported_kernel=str(Path(sys.modules['restar_kernels.attention'].__file__).resolve()))
    print(json.dumps(result,indent=2))
    if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
