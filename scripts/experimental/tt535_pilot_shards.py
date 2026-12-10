"""Run disjoint, resumable TT535 archives on two physical workers."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import Popen
from unittest.mock import patch
import sys

from . import tt535_continuous_pulse as pilot
from .tt4_transfer_trial import _read


def shard(mode, parity, core):
    p=pilot.check()
    def local_plan():
        return dict(p,cases=[c for c in p['cases'] if c['index']%2==parity])
    def frozen(_):
        return _read(pilot.ROOT/'update.json') if mode!='explore' else None
    with patch.object(pilot,'check',local_plan),patch.object(pilot,'fit',frozen),patch.object(pilot,'report',lambda:None):
        pilot.course(core,('explore',) if mode=='explore' else ('train','held'))


def orchestrate(cores):
    p=pilot.check()
    for mode in ('explore','frozen'):
        children=[]
        for parity, core in enumerate(cores):
            logfile=pilot.ROOT/f'{mode}-core-{core}.log'
            with logfile.open('a') as log:
                cmd=[sys.executable,'-u','-m','scripts.experimental.tt535_pilot_shards',
                     '--mode',mode,'--parity',str(parity),'--cores',str(core)]
                children.append(Popen(cmd,stdout=log,stderr=log))
        status=[c.wait() for c in children]
        if any(status):
            raise RuntimeError(f'TT535 {mode} shard stopped: {status}')
        if mode=='explore':
            pilot.fit(p)
    pilot.report()


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--mode',choices=('all','explore','frozen'),default='all')
    ap.add_argument('--parity',type=int,choices=(0,1))
    ap.add_argument('--cores',type=int,nargs='+',default=[3,2])
    a=ap.parse_args()
    if a.mode=='all':
        if len(a.cores)!=2 or a.cores[0]==a.cores[1]:
            ap.error('two separate cores required')
        orchestrate(a.cores)
    else:
        shard(a.mode,a.parity,a.cores[0])
