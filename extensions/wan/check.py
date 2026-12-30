"""GPU integration checks against real upstream attention modules (no weights)."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))

def relative(a,b):
    return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1.e-8))

def check_wan(path):
    from extensions.wan.runtime import use_upstream
    use_upstream('wan',path)
    import torch
    from wan.modules.model import WanSelfAttention,WanCrossAttention,rope_params
    from extensions.wan.adapter import WanAttention
    attn=WanSelfAttention(5120,40).cuda().bfloat16().eval()
    cross=WanCrossAttention(5120,40).cuda().bfloat16().eval()
    x=torch.randn(1,257,5120,device='cuda',dtype=torch.bfloat16)
    context=torch.randn(1,13,5120,device='cuda',dtype=torch.bfloat16)
    lengths=torch.tensor([257],device='cuda',dtype=torch.long)
    grid=torch.tensor([[1,1,257]],device='cuda',dtype=torch.long)
    freqs=torch.cat([rope_params(1024,44),rope_params(1024,42),rope_params(1024,42)],dim=1).cuda()
    ref=attn(x,lengths,grid,freqs)
    cref=cross(x,context,None)
    network=SimpleNamespace(blocks=[SimpleNamespace(self_attn=attn)])
    records=[]
    for method,tau in [('dense',0.),('osr',0.),('osr',.34430920764383344)]:
        adapter=WanAttention(method,tau,expected_tokens=257).install([network])
        try:
            out=attn(x,lengths,grid,freqs)
            error=relative(out,ref)
            assert torch.isfinite(out).all()
            if tau==0:assert error<.008,(method,error)
            calls=adapter.calls
            assert torch.equal(cross(x,context,None),cref),'Cross-attention changed'
            assert adapter.calls==calls==1
            assert adapter.sparse_calls==int(method=='osr')
            records.append(dict(method=method,tau=tau,relative_error=error,cross_attention_unchanged=True))
        finally:adapter.uninstall()
        assert torch.equal(attn(x,lengths,grid,freqs),ref),'Uninstall did not restore native forward'
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wan-upstream',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    from extensions.wan.runtime import configure_attention
    configure_attention('wan','sm90')
    import torch
    torch.manual_seed(20261009)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        report={'wan':check_wan(args.wan_upstream)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
