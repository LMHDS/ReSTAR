"""Generate T2V or I2V with the shared system engine and optional OSR / RIQ."""
import argparse,json,os,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def configure(method,resolution,arch='auto',*,capability=None):
    from restar_kernels.runtime import resolve_arch
    arch=resolve_arch(arch,capability=capability)
    profile=json.loads((ROOT/'configs/hardware'/f'{arch}.json').read_text())
    if method in profile['unsupported_methods']:
        raise ValueError(f'{method} is not a validated preset on {arch}; use osr or osr_riq')
    name='osr_480p10s' if method=='osr' and resolution=='480p' else method
    settings=json.loads((ROOT/'models/infinitystar/configs/methods.json').read_text())[name]
    settings.update(profile['environment'])
    for key in list(os.environ):
        if key.startswith(('INFINITYSTAR_','OSR_KERNEL_','OSR_SM90_','OSR_SM120_','OSR_EXEC_','RIQ_CUDA_')):os.environ.pop(key,None)
    for key,value in settings.items():
        os.environ[key]=str(ROOT/value) if key=='INFINITYSTAR_OSR_PLAN' else value
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    os.environ.setdefault('FLASHINFER_DISABLE_VERSION_CHECK','1')
    return settings

def make_args(res, duration):
    """Args for one (resolution, duration). 480p and 720p are different
    checkpoints with different scale ladders, not just a different `pn`."""
    from infinity.utils.arg_util import Args
    a = Args()
    a.fps = 16
    a.video_frames = duration * 16 + 1
    a.checkpoint_type = 'torch_shard'
    a.vae_path = './infinitystar_videovae.pth'
    a.text_encoder_ckpt = './text_encoder/flan-t5-xl-official'
    a.videovae = 10
    a.model_type = 'infinity_qwen8b'
    a.text_channels = 2048
    a.dynamic_scale_schedule = 'infinity_elegant_clip20frames_v2'
    a.bf16 = 1
    a.use_apg = 1
    a.use_cfg = 0
    a.cfg = 34
    a.tau_image = 1
    a.tau_video = 0.4
    a.apg_norm_threshold = 0.05
    a.append_duration2caption = 1
    a.use_two_stage_lfq = 1
    a.max_repeat_times = 10000
    a.enable_rewriter = 0
    a.context_from_largest_no = 0
    a.context_num_scales = 1
    a.drop_720p_last_scale = 0
    if res == '480p':
        a.pn = '0.40M'
        a.model_path = './infinitystar_8b_480p_weights'
        a.image_scale_repetition = '[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]'
        a.video_scale_repetition = '[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 1]'
        a.semantic_scales = 11
    else:
        a.pn = '0.90M'
        a.model_path = './infinitystar_8b_720p_weights'
        a.image_scale_repetition = '[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]'
        a.video_scale_repetition = '[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 1, 1]'
        a.semantic_scales = 12
    a.detail_scale_min_tokens = 350
    return a

def build_context(a):
    from infinity.schedules.dynamic_resolution import get_dynamic_resolution_meta, get_first_full_spatial_size_scale_index
    from infinity.schedules import get_encode_decode_func
    (drh, tmpl) = get_dynamic_resolution_meta(a.dynamic_scale_schedule, a.video_frames)
    t = tmpl[np.argmin(np.abs(tmpl - 0.571))]
    scale_schedule = drh[t][a.pn]['pt2scale_schedule'][(a.video_frames - 1) // 4 + 1]
    a.first_full_spatial_size_scale_index = get_first_full_spatial_size_scale_index(scale_schedule)
    a.tower_split_index = a.first_full_spatial_size_scale_index + 1
    (_, _, rope_fn, get_scale_pack_info) = get_encode_decode_func(a.dynamic_scale_schedule)
    context_info = get_scale_pack_info(scale_schedule, a.first_full_spatial_size_scale_index, a)
    tau = [a.tau_image] * a.tower_split_index + [a.tau_video] * (len(scale_schedule) - a.tower_split_index)
    return (scale_schedule, context_info, tau, rope_fn)

def generate_i2v(infinity, vae, text_tokenizer, text_encoder, prompt, *, i2v_item, **kw):
    from models.infinitystar.pipeline import gen_one_example as native_generate, transform
    from infinity.models.self_correction import SelfCorrection
    from infinity.schedules import get_encode_decode_func
    from infinity.schedules.dynamic_resolution import get_dynamic_resolution_meta
    global _I2V_LAST
    (a, scales) = (kw['args'], kw['scale_schedule'])
    np.random.seed(kw['g_seed'])
    torch.manual_seed(kw['g_seed'])
    import random
    random.seed(kw['g_seed'])
    (start, end) = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    start.record()
    vae.to('cuda')
    from PIL import Image
    image = transform(Image.fromarray(i2v_item['_rgb']), scales[-1][1] * 16, scales[-1][2] * 16)
    image = image.unsqueeze(0).unsqueeze(2).cuda()
    (encoder, _, _, _) = get_encode_decode_func(a.dynamic_scale_schedule)
    (drh, _) = get_dynamic_resolution_meta(a.dynamic_scale_schedule, a.video_frames)
    with torch.autocast('cuda', enabled=False), torch.no_grad():
        (_, _, gt, _, _, _) = encoder(vae, image, vae_features=None, self_correction=SelfCorrection(vae, a), args=a, infer_mode=True, dynamic_resolution_h_w=drh)
    leak = int(a.tower_split_index)
    expected = sum(json.loads(a.image_scale_repetition))
    assert leak == len(json.loads(a.image_scale_repetition)), (leak, a.image_scale_repetition)
    assert len(gt) == expected, (len(gt), expected)
    end.record()
    del image
    _I2V_LAST = {'item': i2v_item, 'codes': gt, 'start': start, 'end': end, 'gt_leak': leak, 'shape': [int(a.video_frames), scales[-1][1] * 16, scales[-1][2] * 16, 3]}
    print(f"[i2v] condition={i2v_item['image_path']} gt_leak={leak} codes={len(gt)}", flush=True)
    return native_generate(infinity, vae, text_tokenizer, text_encoder, prompt, gt_leak=leak, gt_ls_Bl=gt, **kw)

def generate_request(model,vae,tokenizer,text_encoder,a,scales,context,tau,rope,prompt,seed,image=None):
    import torch
    from models.infinitystar.pipeline import gen_one_example
    kw=dict(g_seed=seed,cfg_list=a.cfg,tau_list=tau,scale_schedule=scales,
            vae_type=a.vae_type,low_vram_mode=True,args=a,
            get_visual_rope_embeds=rope,context_info=context)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        if image is not None:
            return generate_i2v(model,vae,tokenizer,text_encoder,prompt,i2v_item=image,**kw)
        return gen_one_example(model,vae,tokenizer,text_encoder,prompt,**kw)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['dense','osr','osr_fp8','osr_riq'],default='osr')
    p.add_argument('--resolution',choices=['720p','480p'],default='720p')
    p.add_argument('--prompt',required=True)
    p.add_argument('--image',default='',help='Condition image for I2V; omit for T2V')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--warmup',type=int,choices=[0,1],default=1)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--cpu-threads',type=int,default=8)
    p.add_argument('--weights-dir',type=Path,default=ROOT)
    p.add_argument('--arch',choices=['auto','sm90','sm120'],default=os.environ.get('RESTAR_ARCH','auto'))
    p.add_argument('--dry-run',action='store_true',help='Validate GPU and print resolved configuration without loading weights')
    cli=p.parse_args()
    if cli.repeats < 1 or cli.cpu_threads < 1:p.error('--repeats and --cpu-threads must be positive')
    if cli.method=='osr_riq' and cli.resolution!='480p':p.error('OSR+RIQ is configured for 480p/10s')
    if cli.method=='osr_fp8' and cli.resolution!='720p':p.error('OSR+FFN FP8 is configured for 720p/5s')
    settings=configure(cli.method, cli.resolution, cli.arch)
    if cli.dry_run:
        print(json.dumps({'method':cli.method,'resolution':cli.resolution,'settings':settings},indent=2))
        return
    global np,torch
    import numpy as np
    import torch
    torch.set_num_threads(cli.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from infinity.utils.load import load_visual_tokenizer
    from models.infinitystar.pipeline import load_tokenizer,load_transformer,save_video,offload_vae_decode_path_for_ar
    from infinity.models.basic_restar import prepare_ffn_fp8_for_inference
    duration=5 if cli.resolution=='720p' else 10
    a=make_args(cli.resolution,duration)
    for key in ('model_path','vae_path','text_encoder_ckpt'):
        setattr(a,key,str(cli.weights_dir/Path(getattr(a,key))))
    scales,context,tau,rope=build_context(a)
    tokenizer,text_encoder=load_tokenizer(t5_path=a.text_encoder_ckpt)
    vae=load_visual_tokenizer(a).float().cuda();model=load_transformer(vae,a)
    prepare_ffn_fp8_for_inference(model)
    image=None
    if cli.image:
        import cv2
        rgb=cv2.imread(cli.image)
        if rgb is None:raise ValueError('Unreadable condition image: '+cli.image)
        rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
        image={'_rgb':rgb,'image_path':cli.image}
    prompt=f'<<<t={duration}s>>>{cli.prompt}'
    durations=[];peaks=[]
    for i in range(cli.warmup+cli.repeats):
        offload_vae_decode_path_for_ar(vae)
        measured = i >= cli.warmup
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        generated,aux=generate_request(model,vae,tokenizer,text_encoder,a,scales,context,tau,rope,prompt,cli.seed,image)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if measured:
            durations.append(elapsed)
            peaks.append(torch.cuda.max_memory_allocated())
        frames=generated.detach().cpu().numpy().astype(np.uint8)
        del generated,aux
    cli.output.parent.mkdir(parents=True,exist_ok=True)
    save_video(frames,fps=a.fps,save_filepath=str(cli.output))
    from tools.runtime_info import runtime_info
    receipt=cli.weights_dir/'restar_download.json'
    report={'method':cli.method,'task':'I2V' if image else 'T2V','resolution':cli.resolution,'duration':duration,
            'prompt':cli.prompt,'fps':a.fps,'frame_shape':list(frames.shape),
            'scale_schedule':[list(scale) for scale in scales],
            'image_sha256':hashlib.sha256(Path(cli.image).read_bytes()).hexdigest() if cli.image else None,
            'weights_receipt':json.loads(receipt.read_text()) if receipt.is_file() else None,
            'runtime':runtime_info(),
            'seed':cli.seed,'latency_seconds':durations,'mean_latency_seconds':float(np.mean(durations)),
            'peak_allocated_bytes':peaks,'frames_sha256':hashlib.sha256(frames.tobytes()).hexdigest(),
            'timing':'synchronized full request including text/image encoding, AR routing and cache encoding/decoding, and VAE; excludes model load and file output',
            'warmup':cli.warmup,'settings':settings}
    cli.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
