"""Wan2.2 T2V-A14B generation with native dense attention or single-source OSR."""
import argparse
import json
from pathlib import Path
from models.common import ROOT,source_revision,timed,export_video,save_report
from .runtime import configure_attention,use_upstream

def main():
    cfg = json.loads((Path(__file__).resolve().parent/'config.json').read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=('dense','osr'),default='osr')
    p.add_argument('--osr-implementation',choices=('legacy','wan-b1-sm90-v1','wan-b1-sm90-v2'),default='legacy')
    p.add_argument('--dense-layers',type=int,nargs='*',default=[])
    p.add_argument('--weights-dir',type=Path)
    p.add_argument('--upstream',type=Path)
    p.add_argument('--prompt',required=True)
    p.add_argument('--negative-prompt',default='')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=cfg['steps'])
    p.add_argument('--size',choices=('832x480','1280x720'),default='832x480')
    p.add_argument('--shift',type=float,default=cfg['shift'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tau',type=float,default=cfg['tau'])
    p.add_argument('--dense-steps',type=int,default=0)
    p.add_argument('--arch',default='auto',choices=('auto','sm90','sm120'))
    p.add_argument('--warmup',type=int,choices=(0,1),default=0)
    p.add_argument('--dry-run',action='store_true')
    args = p.parse_args()
    cfg['width'], cfg['height'] = map(int, args.size.split('x'))
    cfg['shift'] = args.shift
    expected_tokens = ((cfg['frames']-1)//4+1)*(cfg['height']//16)*(cfg['width']//16)
    if not 0 < args.shift < float('inf'):
        p.error('shift must be finite and positive')
    if args.steps < 1 or args.tau < 0 or args.dense_steps < 0:
        p.error('steps must be positive; tau and dense-steps must be nonnegative')
    if any(layer < 0 or layer >= 40 for layer in args.dense_layers):
        p.error('dense-layers must be zero-based Wan layer indices in [0,39]')
    settings = configure_attention('wan',args.arch)
    if args.dry_run:
        print(json.dumps({'model':'wan','method':args.method,'osr_implementation':args.osr_implementation,'dense_layers':args.dense_layers,'config':cfg,'tau':args.tau,'settings':settings},indent=2))
        return
    if args.weights_dir is None:
        p.error('--weights-dir is required for generation')
    upstream = use_upstream('wan',args.upstream)
    import numpy as np
    import torch
    from wan.text2video import WanT2V
    from wan.configs import WAN_CONFIGS
    from .loading import streamed_models
    from .adapter import WanAttention
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with streamed_models() as loading:
        pipe,load_seconds = timed(lambda: WanT2V(WAN_CONFIGS['t2v-A14B'],str(args.weights_dir),
            device_id=0,t5_cpu=False,init_on_cpu=False,convert_model_dtype=True))
    hook = WanAttention(args.method,args.tau,expected_tokens=expected_tokens,dense_steps=args.dense_steps,
                        dense_layers=args.dense_layers,arch=args.arch,osr_implementation=args.osr_implementation)
    hook.install([pipe.high_noise_model,pipe.low_noise_model])
    try:
        for request in range(args.warmup+1):
            hook.reset()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                video,seconds = timed(lambda: pipe.generate(args.prompt,size=(cfg['width'],cfg['height']),
                    frame_num=cfg['frames'],shift=cfg['shift'],sample_solver='unipc',sampling_steps=args.steps,
                    guide_scale=tuple(cfg['guidance_scale']),n_prompt=args.negative_prompt,
                    seed=args.seed,offload_model=False))
            peak = torch.cuda.max_memory_allocated()
            if not torch.isfinite(video).all():
                raise RuntimeError('Nonfinite Wan output')
            frames = ((video.float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().numpy()
            del video
        fingerprint = export_video(frames,args.output,16)
        save_report(args.output,{'model':'wan','method':args.method,'prompt':args.prompt,
            'negative_prompt':args.negative_prompt or pipe.sample_neg_prompt,'seed':args.seed,'steps':args.steps,'tau':args.tau,'dense_steps':args.dense_steps,
            'osr_implementation':args.osr_implementation,'method_version':('1.0' if args.method=='osr' else None),'dense_layers':args.dense_layers,
            'config':cfg,'settings':settings,'upstream':source_revision(upstream),'loading':loading,
            'frame_shape':list(frames.shape),'fps':16,'file_sha256':fingerprint,'warmup':args.warmup,
            'model_load_seconds':load_seconds,'request_seconds':seconds,'peak_allocated_bytes':peak,
            'self_attention_calls':hook.calls,'sparse_calls':hook.sparse_calls,
            'timing':'Synchronized request includes text encoding, diffusion and VAE; excludes model load and file output. warmup=0 may include JIT.'})
    finally:
        hook.uninstall()

if __name__=='__main__':main()
