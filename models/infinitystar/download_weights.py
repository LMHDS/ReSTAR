"""Download only the requested official InfinityStar checkpoint and shared assets."""
import argparse
import json
from pathlib import Path

REPO='FoundationVision/InfinityStar'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resolution',choices=('480p','720p','both'),required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--revision',default='3480598274c0c87c342a24d201fa3549506b5be5',help='Use an immutable HF commit to reproduce a previous download')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    resolutions=['480p','720p'] if args.resolution=='both' else [args.resolution]
    if not args.check_only:
        from huggingface_hub import HfApi,snapshot_download
        commit=HfApi().model_info(REPO,revision=args.revision).sha
        patterns=['infinitystar_videovae.pth','text_encoder/flan-t5-xl-official/*']
        patterns += [f'infinitystar_8b_{r}_weights/*' for r in resolutions]
        snapshot_download(REPO,revision=commit,allow_patterns=patterns,local_dir=str(args.output))
        (args.output/'restar_download.json').write_text(json.dumps({'repository':REPO,'commit':commit,'patterns':patterns},indent=2)+'\n')
    missing=[]
    if not (args.output/'infinitystar_videovae.pth').is_file():missing.append('infinitystar_videovae.pth')
    text=args.output/'text_encoder/flan-t5-xl-official'
    if not (text/'config.json').is_file() or not any(text.glob('*.bin')) and not any(text.glob('*.safetensors')):
        missing.append(str(text))
    for r in resolutions:
        directory=args.output/f'infinitystar_8b_{r}_weights'
        index=directory/'model.safetensors.index.json'
        if not index.is_file():missing.append(str(index));continue
        shards=set(json.loads(index.read_text())['weight_map'].values())
        missing.extend(str(directory/s) for s in shards if not (directory/s).is_file())
    if missing:raise SystemExit('Missing assets: '+', '.join(missing))
    print('All checkpoint shards, VAE and text-encoder weights are present.')

if __name__=='__main__':main()
