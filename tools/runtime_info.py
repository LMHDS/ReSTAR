"""Record the selected GPU, software versions and source revision."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys


def runtime_info():
    import torch
    root=Path(__file__).resolve().parents[1]
    result={'python':sys.version.split()[0], 'torch':torch.__version__, 'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(), 'capability':list(torch.cuda.get_device_capability())}
    for name in ('triton','nvidia-cutlass-dsl','flash-attn','flashinfer-python','transformers','numpy'):
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    r=subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True)
    result['git_commit']=r.stdout.strip() if r.returncode==0 else None
    status=subprocess.run(['git','-C',str(root),'status','--porcelain'],capture_output=True,text=True)
    result['git_dirty']=bool(status.stdout.strip()) if status.returncode==0 else None
    return result


if __name__=='__main__':
    print(json.dumps(runtime_info(),indent=2))
