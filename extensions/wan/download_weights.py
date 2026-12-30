"""Download official Wan2.2 weights, only when this extension is requested."""
import argparse,json
from pathlib import Path
from .runtime import upstream_spec

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--revision')
    args=p.parse_args()
    from huggingface_hub import HfApi,snapshot_download
    spec=upstream_spec('wan');repo=spec['weights_repo']
    commit=HfApi().model_info(repo,revision=args.revision or spec.get('weights_revision','main')).sha
    snapshot_download(repo,revision=commit,local_dir=str(args.output))
    (args.output/'restar_download.json').write_text(json.dumps({'repository':repo,'commit':commit},indent=2)+'\n')
    print('Downloaded',repo,commit)

if __name__=='__main__':main()
