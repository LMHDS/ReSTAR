"""Dispatch model-specific CLIs while retaining the InfinityStar default."""
from pathlib import Path
import importlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def main():
    from models.registry import split_model_args
    model,args=split_model_args(sys.argv[1:])
    sys.argv=[sys.argv[0],*args]
    importlib.import_module(f'models.{model}.generate').main()

if __name__=='__main__':main()
