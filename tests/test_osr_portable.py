"""Independent exact/pooled reference, GQA, partial tiles and compact RIQ layouts."""
import os
import torch
from restar_kernels.attention import restar_attention
from restar_kernels.attention.interface import _pack_exact_route
from restar_kernels.attention.preprocess import _reduce_kv


def reference(q,k,v,bits):
    repeats=q.shape[2]//k.shape[2]
    kc,vc=_reduce_kv(k,v)
    kk=k.float().repeat_interleave(repeats,2)
    vv=v.float().repeat_interleave(repeats,2)
    kc=kc.float().repeat_interleave(repeats,2)
    vc=vc.float().repeat_interleave(repeats,2)
    counts=(k.shape[1]-torch.arange(kc.shape[1],device=q.device)*64).clamp(max=64).float()
    vbar=vc/counts[None,:,None,None]
    mask=bits[:,torch.arange(q.shape[1],device=q.device)//64].permute(0,2,1,3)
    logits=torch.einsum('bqhd,bkhd->bhqk',q.float(),kk)*q.shape[-1]**-.5
    logits=logits.masked_fill(~mask[...,torch.arange(k.shape[1],device=q.device)//64],-torch.inf)
    pooled=torch.einsum('bqhd,bnhd->bhqn',q.float(),kc)*q.shape[-1]**-.5+counts.log()
    pooled=pooled.masked_fill(mask,-torch.inf)
    lse=torch.logsumexp(torch.cat((logits,pooled),-1),-1)
    out=torch.einsum('bhqk,bkhd->bqhd',(logits-lse[...,None]).exp(),vv)
    out+=torch.einsum('bhqn,bnhd->bqhd',(pooled-lse[...,None]).exp(),vbar)
    return out,lse.permute(0,2,1)


def compare(out,lse,expected,expected_lse):
    rel=float((out.float()-expected).norm()/expected.norm().clamp_min(1e-9))
    lse_error=float((lse-expected_lse).abs().max())
    assert rel<.008,(rel,lse_error)
    assert lse_error<.04,(rel,lse_error)
    print(f'  relative L2={rel:.6f}, LSE max error={lse_error:.6f}',flush=True)


def test_explicit_routes_and_gqa():
    os.environ['OSR_KERNEL_BACKEND']='cute'
    torch.manual_seed(91)
    B,LQ,LK,HQ,HK,D=2,129,4161,8,2,128
    k=torch.randn(B,LK,HK,D,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k)
    q=(k[:,:LQ].repeat_interleave(HQ//HK,2)+.2*torch.randn(B,LQ,HQ,D,device='cuda')).to(torch.bfloat16).contiguous()
    shape=(B,(LQ+63)//64,HQ,(LK+63)//64)
    for name in ('dense','pooled','mixed'):
        bits=torch.rand(shape,device='cuda')<.3
        if name=='dense':bits.fill_(True)
        if name=='pooled':bits.fill_(False)
        # Incomplete tails are protected by the model's routing contract.
        bits[...,-1]=True
        out,lse=restar_attention(q,k,v,route=_pack_exact_route(bits),return_lse=True)
        print(name,flush=True)
        compare(out,lse,*reference(q,k,v,bits))


def test_compact_history_map():
    torch.manual_seed(31)
    B,LQ,LK,HQ,HK,D=1,128,4096,8,2,128
    q=torch.randn(B,LQ,HQ,D,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(B,LK,HK,D,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k)
    kept=torch.tensor([1,5,33,63],device='cuda')
    bits=torch.zeros((B,2,HQ,LK//64),device='cuda',dtype=torch.bool)
    bits[...,kept]=True
    kc,vc=_reduce_kv(k,v)
    compact_k=k.view(B,-1,64,HK,D)[:,kept].reshape(B,-1,HK,D).contiguous()
    compact_v=v.view(B,-1,64,HK,D)[:,kept].reshape(B,-1,HK,D).contiguous()
    mapping=torch.full((LK//64,HK),-1,device='cuda',dtype=torch.int32)
    mapping[kept]=torch.arange(len(kept),device='cuda',dtype=torch.int32)[:,None]
    out,lse=restar_attention(q,compact_k,compact_v,route=_pack_exact_route(bits),
        pooled_k=kc,pooled_v=vc,exact_block_map=mapping,return_lse=True)
    print('compact history with original summaries',flush=True)
    compare(out,lse,*reference(q,k,v,bits))

if __name__=='__main__':
    test_explicit_routes_and_gqa()
    test_compact_history_map()
