"""Check the selected CUDA device before loading model weights."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from restar_kernels.runtime import resolve_arch

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch',default='auto')
    args=p.parse_args()
    print(resolve_arch(args.arch))
