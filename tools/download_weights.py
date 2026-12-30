"""Download the official InfinityStar checkpoints for the core method."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.registry import split_model_args

def main():
    _, rest = split_model_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *rest]
    from models.infinitystar.download_weights import main as download
    download()

if __name__ == '__main__':
    main()
