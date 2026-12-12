"""Whole-game replication of the fixed optical clock on a separate historical course."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt732_stroke_clock as K, tt731_report as Q, tt709_identical_points as I
from .tt4_transfer_trial import _read,_write,_hash

M,T,C = K.M,K.M.T,Q.C
ROOT = Path('artifacts/tt733_clock_games')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    K.check()
    assert _read(K.ROOT/'summary.json')['stats']['all']['advance'][3]
    with M.context(),C.context():
        deck = T.check()['deck']
    old = set()
    for root in (M.ROOT,K.V.ROOT):
        d = _read(root/'protocol.json')['deck']
        old.update(d['continuation_ids'])
        old.update(v['id'] for v in d['assessment'])
    assert not old.intersection(set(deck['continuation_ids'])|{v['id'] for v in deck['assessment']})
    files = [Path(__file__),Path(K.__file__),Path(C.__file__),Path(I.__file__),Path(Q.__file__),
             Path(M.__file__),Path(T.__file__),M.F.MODEL,M.C.S.MODEL,C.PLAN,M.BANK,K.ROOT/'summary.json']
    _write(PLAN,dict(deck=deck,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT731 drive on the 24 TT595 historical closing starts. Repeat complete games with '
        'the frozen TT732 shift. Timing advance from original cue +10 reading only. No learning. '
        'Original TT731 scores partially seen, no slow-shot screening before protocol. Reuse a '
        'whole native point only after TT709 exact check and no delay anywhere on that point. '
        'From the first point with a delay run live from launch through the actual arm failure. '
        'Compare the earliest intervention of each altered streak on the same incoming ball, '
        'report first paid outcomes, any additional changes, returns and full time.',
        gate='Retain for integration only with >=2 net first rescues, <=1 loss, improved total '
        'and no lower median or more immediate failures. Report a small number of opportunities '
        'as limited evidence. No tuning or fresh qualification.'))


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Player=Player)


class Player(C.Player):
    def command(self,x,q,ref,stride,lo,hi):
        # The original controller still updates its observation clock and recovery logic.
        v = super().command(x,q,ref,stride,lo,hi)
        a = self.active
        if not a or 'drive' not in a or a['expired']:
            return v
        j = self.tick-1-a['start']-10
        w = self.windows[-1]
        if j==0 and (n:=K.delay(x)):
            shifted = K.transport(x,n)
            d = self.model.read(shifted,q,np.array(w['prev']),ref)[1]
            a.update(wait=n,shifted=d)
            w.update(wait=n,shifted=d.tolist())
        if 'wait' not in a:
            return v
        t = j-a['wait']
        if not 0<=t<10:
            return np.zeros(6)
        body = np.array(w['ticks'][-1]['s'])
        return np.r_[np.clip(a['shifted'][t]-self.model.actor.gain@body,-.8,.8),0.]


def reproduce(point,card,shot,j,count,model,memory):
    if any('x' not in w or K.delay(w['x']) for w in point['windows']):
        return False
    r = I.rebuild(point,card,shot,j,count,model,memory)
    return r is not None and r[0].state()==memory.state() and I.equivalent(r[1],point)


def run(part):
    p = T.check()
    M.A.S.C.worker([part])
    with np.load(M.BANK) as data:
        model = M.Model(data)
    for i in range(part,24,4):
        dest = T.path('drive',i)
        source = C.ROOT/dest.name
        src = _read(source)
        assert src['complete'] and src['protocol']==_hash(C.PLAN)
        assert M.A.S.match.verify_stream(src,p['deck'],i)==src['returns']
        if dest.exists():
            assert _read(dest)['protocol']==_hash(PLAN) and _read(dest)['source']==_hash(source)
            continue
        start = process_time()
        memory = C.Memory('drive')
        z = dict(protocol=_hash(PLAN),source=_hash(source),role='drive',index=i,points=[],returns=0,
                 complete=False,start=memory.state(),reused=0)
        while not z['complete']:
            j = len(z['points'])
            card,shot = M.A.S.match.serve(p['deck'],i,j)
            if j==z['reused'] and reproduce(src['points'][j],card,shot,j,z['returns'],model,memory):
                pt = src['points'][j]
                z['reused'] += 1
            else:
                pt = T.point(card,shot,j,z['returns'],model,memory)
            assert pt['reason']!='timeout'
            z['points'].append(pt)
            z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'],end=memory.state())
            M.A.S.match.verify_stream(z,p['deck'],i)
        z['cpu'] = process_time()-start
        _write(dest,z)
        print(i,z['reused'],src['returns'],z['returns'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with M.context(),C.context(),context():
            run(int(sys.argv[1]))
