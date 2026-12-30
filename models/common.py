"""Shared deployment utilities; model checkpoints remain external assets."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def source_revision(path):
    root = subprocess.run(['git','-C',str(path),'rev-parse','--show-toplevel'],capture_output=True,text=True)
    if root.returncode != 0 or Path(root.stdout.strip()).resolve() != Path(path).resolve():
        return {'path':str(path),'commit':None,'dirty':None}
    r = subprocess.run(['git','-C',str(path),'rev-parse','HEAD'], capture_output=True,text=True)
    status = subprocess.run(['git','-C',str(path),'status','--porcelain'], capture_output=True,text=True)
    return {'path':str(path), 'commit':r.stdout.strip() if r.returncode == 0 else None,
            'dirty':bool(status.stdout.strip()) if status.returncode == 0 else None}

def timed(fn):
    import torch
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter()-start

def export_video(frames, output, fps):
    import imageio.v2 as imageio
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output), fps=fps, codec='libx264', macro_block_size=1,
                            ffmpeg_params=['-crf','18','-threads','4']) as writer:
        for frame in frames:
            writer.append_data(frame)
    return hashlib.sha256(output.read_bytes()).hexdigest()

def save_report(output, report):
    from tools.runtime_info import runtime_info
    report['runtime'] = runtime_info()
    Path(output).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
