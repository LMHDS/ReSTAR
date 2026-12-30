"""Fetch a pinned model deployment into a new directory without modifying other checkouts."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from models.common import ROOT,source_revision
from .runtime import upstream_spec,use_upstream

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    args.model = 'wan'
    target=(args.output or ROOT/'third_party'/args.model).expanduser().resolve()
    spec=upstream_spec(args.model)
    if not args.check_only:
        if target.exists():p.error(f'Destination already exists: {target}; use --check-only or a new path')
        target.parent.mkdir(parents=True,exist_ok=True)
        command=['git']
        ssh=subprocess.run(['git','-C',str(ROOT),'config','--get','core.sshCommand'],capture_output=True,text=True)
        if ssh.returncode==0:command+=['-c','core.sshCommand='+ssh.stdout.strip()]
        subprocess.run([*command,'init',str(target)],check=True)
        subprocess.run([*command,'-C',str(target),'remote','add','origin',spec['url']],check=True)
        subprocess.run([*command,'-C',str(target),'fetch','--depth','1','origin',spec['commit']],check=True)
        subprocess.run([*command,'-C',str(target),'checkout','--detach','FETCH_HEAD'],check=True)
        if ssh.returncode==0:
            subprocess.run(['git','-C',str(target),'config','core.sshCommand',ssh.stdout.strip()],check=True)
    use_upstream(args.model,target)
    revision=source_revision(target)
    if revision['commit'] != spec['commit'] or revision['dirty']:
        p.error('Upstream must be at the pinned commit with a clean working tree')
    print(json.dumps({'model':args.model,**revision},indent=2))

if __name__=='__main__':main()
