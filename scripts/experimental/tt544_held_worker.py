"""Run the sealed TT544 authority roots in a separate, nonoverlapping world."""
import argparse
from pathlib import Path
from subprocess import Popen
from time import sleep
from unittest.mock import patch
import os
import signal
import sys

from . import tt544_flight_restoration as experiment


def held(core):
    p=experiment.check()
    rows=[c for c in p['cases'] if c['role']=='authority']
    with patch.object(experiment,'check',lambda:dict(p,cases=rows)),patch.object(experiment,'report',lambda:None):
        experiment.native(core,None)


def guard(core,pid):
    assert b'tt544_flight_restoration' in Path(f'/proc/{pid}/cmdline').read_bytes()
    p=experiment.check()
    train=[c['index'] for c in p['cases'] if c['role']=='train']
    authority=[c['index'] for c in p['cases'] if c['role']=='authority']
    def exists(i):return (experiment.ROOT/f'case-{i:02d}.json.gz').exists()
    if any(exists(i) for i in authority):raise ValueError('Authority tail must be untouched before sharding')
    ch=Popen([sys.executable,'-u','-m','scripts.experimental.tt544_held_worker','--core',str(core)])
    paused=False
    try:
        while ch.poll() is None:
            if not paused and exists(train[-2]):
                os.kill(pid,signal.SIGSTOP);paused=True
                print('TT544 guarded train worker while held roots settle',flush=True)
            sleep(.25)
        if ch.returncode:raise RuntimeError(f'TT544 held worker stopped with {ch.returncode}')
    finally:
        if ch.poll() is None:ch.terminate();ch.wait()
        if paused:
            os.kill(pid,signal.SIGCONT)
            print('TT544 resumed original train worker',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--core',type=int,required=True)
    a.add_argument('--guard',type=int)
    v=a.parse_args()
    if v.guard:guard(v.core,v.guard)
    else:held(v.core)
