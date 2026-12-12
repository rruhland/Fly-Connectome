"""Verify transfer through all nine actuator response changes."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
from . import tt986_actuator_switch as M,tt985_actuator_audit as V
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt987_switch_replay')
PLAN = ROOT/'protocol.json'
S,W,K = V.S,V.W,V.K


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(M.PLAN)
    files = [Path(__file__),M.PLAN,Path(V.__file__),Path(W.__file__),M.ROOT/'summary.json']
    for role,v in _read(M.ROOT/'summary.json')['result'].items():
        for i,h in zip(p['indices'],v['files'],strict=True):
            f = M.path(role,i)
            assert _hash(f)==h
            files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p['method'] = 'Independent TT985 command and clearance replay for all TT986 points. Include missed feeds. Compare first delivered openings after replacement serves.'
    _write(PLAN,p)


def path(role,i):
    return ROOT/f'{role}-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    os.sched_setaffinity(0,{slot})
    role = p['roles'][slot]
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),patch.object(S.M.C.core,'draw',K.H.E.W.A.DRAW)):
        a.max_steps = 1000000
        for j,i in enumerate(p['indices']):
            f = path(role,i)
            if f.exists():
                continue
            start = process_time()
            rows = []
            for pt in _read(M.path(role,i))['points']:
                with S.C.NEAR.local.partner.enabled([]):
                    rows.append(V.check(a,cad,pt,p['gains'][j//2]))
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))
            print(role,i,len(rows),flush=True)


def report():
    p = _read(PLAN)
    rows,files,cpu,matches = [],{},0.,[]
    for i in p['indices']:
        openings = []
        for role in p['roles']:
            f = path(role,i)
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            files[f.name] = _hash(f)
            cpu += z['cpu']
            rows.extend(z['rows'])
            openings.append(next(r['opening'] for r in z['rows'] if r['opening']))
        matches.append(len(set(openings))==1)
    s = dict(points=len(rows),samples=sum(r['samples'] for r in rows),
        nearest=min(r['min_m'] for r in rows),matches=matches,cpu=cpu)
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,**s))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
