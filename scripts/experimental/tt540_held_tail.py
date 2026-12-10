"""Play unopened TT540 held indices on one separate native worker."""
import argparse
from pathlib import Path
from subprocess import Popen
from time import sleep
import os
import signal
import sys

from . import tt540_innovation_actor as e
from .tt19_view_full_game import digest_json


def play(core,ids):
    p=e.check();w=e._read(e.MODEL)
    assert set(ids).issubset(p['assessment_indices'])
    K=dict(stock=None,learned=w['weights'],blind=w['outcome_blind'])
    e.C.worker([core])
    for i in ids:
        for mode in sorted(K,key=lambda k:digest_json([e.SEED,k,i])):
            e.stream(p,i,mode,K[mode])


def guard(original,core,ids):
    # The main worker has no transport lock. Keep it paused before it can
    # reach the already claimed tail, then let it verify and skip those tapes.
    p=e.check()
    if not ids or ids!=list(range(ids[0],p['assessment_indices'][-1]+1)):
        raise ValueError('Only the untouched contiguous tail may be claimed')
    if any(e.path(k,i).exists() for i in ids for k in ('stock','learned','blind')):
        raise ValueError('Tail is not untouched')
    cmdline=Path(f'/proc/{original}/cmdline').read_bytes()
    if b'tt540_innovation_actor' not in cmdline:raise ValueError('Wrong original PID')
    cutoff=ids[0]-1
    cmd=[sys.executable,'-u','-m','scripts.experimental.tt540_held_tail',
         '--core',str(core),'--indices',*[str(i) for i in ids]]
    paused=False
    ch=Popen(cmd)
    try:
        while ch.poll() is None:
            if not paused and any(e.path(r,cutoff).exists() for r in ('stock','learned','blind')):
                os.kill(original,signal.SIGSTOP);paused=True
                print('TT540 original paused at completed pre-tail point boundary',flush=True)
            sleep(.25)
        if ch.returncode:raise RuntimeError(f'Tail native worker exit {ch.returncode}')
    finally:
        if ch.poll() is None:ch.terminate();ch.wait()
        if paused:
            os.kill(original,signal.SIGCONT)
            print('TT540 original resumed after tail ownership released',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--core',type=int,required=True)
    a.add_argument('--indices',type=int,nargs='+',required=True)
    a.add_argument('--guard-original',type=int)
    o=a.parse_args()
    if o.guard_original:guard(o.guard_original,o.core,o.indices)
    else:play(o.core,o.indices)
