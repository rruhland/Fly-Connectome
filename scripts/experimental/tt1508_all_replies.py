"""Reconstruct every earned TT1507 incoming ball and diagnose stroke coverage."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1507_new_target as N
from .tt4_transfer_trial import _read,_write,_hash

C,L = N.G.C,N.L
ROOT = Path('artifacts/tt1508_all_replies')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'cuts.npz'


def design():
    ROOT.mkdir()
    p = _read(N.PLAN)
    src = N.FOLDER/'prior.json'
    files = [Path(__file__),Path(C.__file__),N.PLAN,src,N.FOLDER/'summary.json',L.BANK]
    with np.load(L.BANK) as f:
        paths = dict(f)
    with np.load(N.FOLDER/'policy.npz') as f:
        target = dict(f)
    y = np.array([r['legal'][1] for r in _read(C.S.ROOT/'summary.json')['rows']])
    feedback = dict(target,y=np.c_[target['y'][:,0],y])
    cases = []
    for i,h in enumerate(_read(src)['files']):
        f = N.FOLDER/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(_read(f)['points']):
            for r in C.D.B.point_rows(pt,i,'tt1507'):
                if not r['leg']:
                    continue
                t = pt['windows'][r['leg']]['ticks'][0]
                a,b,c = [L.pick(bank,p['fixed'],t['x'],t['q']) for bank in (paths,target,feedback)]
                cases.append(dict(i=i,j=j,k=r['leg'],f=str(f),paid=r['paid'],launch=r['launch'],
                    family=r['family'],prefix=r['prefix'],picks=[b,c],library=a))
    assert len(cases)==25
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],cases=cases,fixed=_read(C.PLAN)['fixed'],
        method='All earned approaches from TT1507 prior, including slower and central '
        'shots outside the training domain. Reuse TT1504 without changing choices. '
        'Check every original exit and score 76 history and 64 motor variants at onset. '
        'Count prior losses with any legal option by family and the outcome of removing '
        'the wing restriction in isolation. Historical teacher diagnosis only.'))


def run(slot):
    with patch.multiple(C,ROOT=ROOT,PLAN=PLAN,DATA=DATA):
        C.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
