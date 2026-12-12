"""Deploy the pooled TT956 edit with continuing feedback in paired mixed practice."""
from pathlib import Path
from contextlib import contextmanager
from itertools import chain
from unittest.mock import patch
import sys
import numpy as np
from . import tt956_motion_planes as U,tt957_mixed_practice as B
from .tt4_transfer_trial import _read,_write,_hash

Y,G,V = B.Y,B.G,U.V
ROOT = Path('artifacts/tt958_live_edits')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    s = _read(U.ROOT/'summary.json')
    assert s['reuse']
    rows = []
    files = [B.PLAN,U.PLAN,U.ROOT/'summary.json',Path(__file__),Path(B.__file__)]
    for i,h in enumerate(s['files']):
        f = U.path(i)
        assert _hash(f)==h
        files.append(f)
        rows.extend(_read(f)['rows'])
    wins = np.sum([r['previous'] for r in rows],axis=0)
    best = int(np.argmax(wins))
    assert wins[best]>sum(r['prior'] for r in rows)
    delta = U.probes(_read(U.PLAN)['axes']['previous'])[best,:20]
    p['pins'].update(_read(U.PLAN)['pins'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(roles=['edit'],scores=wins.tolist(),selection=best,delta=delta.tolist(),
        method='From the TT957 start on the same assigned 24 mixed games '
        'apply the most rewarded single TT956 edit in the earlier plane. '
        'Cue on the actual public crossing at y=.10 using TT954 key. '
        'Use live optics, body and feedback commands, clip after addition '
        'for 20 controls until outgoing. Continue online skill and timing '
        'updates. Pre-onset recovery perturbations included. Same opponent '
        'and player otherwise. No tuning or privileged observations.',
        gate='Require two net saves on first directly changed approaches '
        'without a lost opening, higher total and median at least unchanged. '
        'Check partner rate, right outcomes, count new immediate losses. '
        'Stop this use of the plane if it fails. Practice only.')
    _write(PLAN,p)


def changed(u,delta,t):
    if t is None or t>=len(delta):
        return u
    v = u.copy()
    v[:5] = np.clip(v[:5]+delta[t],-.8,.8)
    return v


class Player(Y.Player):
    def command(self,x,q,ref,stride,lo,hi):
        u = super().command(x,q,ref,stride,lo,hi)
        if self.active is not None and not self.active['expired']:
            return u
        # Use only observations through this tick for recovery commands.
        cue = V.cue(dict(pre=list(self.history)))
        if cue and x is not None and x[4]<-.85:
            return changed(u,self.model.delta,cue[0]-1)
        return u


class Select(Y.Select):
    def step(self,j,x,q,prev,ref,limits):
        m = self.m
        if not j:
            if m.recheck is None:
                pre = list(m.pre)
            else:
                pre = next(m.recheck)
                m.recheck = chain([pre],m.recheck)
            cue = V.cue(dict(pre=pre))
            self.lead = cue[0] if cue else None
        u = super().step(j,x,q,prev,ref,limits)
        return changed(u,m.delta,None if self.lead is None else self.lead+j)


@contextmanager
def course(a):
    with Y.course(a),patch.object(Y.J.T,'Player',Player),patch.object(Y.J.C,'Motion',Select),patch.object(Y.J.G,'Movement',Select):
        yield


def motor(role):
    m = Y.motor('early')
    m.delta = np.array(_read(PLAN)['delta'])
    return m


def run():
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=('edit',),INDICES=list(range(B.N)),motor=motor,context=course):
        G.run('edit',1)


def stats(folder,role):
    s = _read(folder/f'{role}.json')
    right = []
    for i,h in enumerate(s['files']):
        f = folder/f'{role}-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        for pt in g['points']:
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                if V.cue(w):
                    right.append([i,w['t'],c['legal']])
    return right


def report():
    changes = []
    base,new = _read(B.ROOT/'early.json'),_read(ROOT/'edit.json')
    for i in range(B.N):
        a,b = _read(B.ROOT/f'early-{i:02}.json.gz'),_read(ROOT/f'edit-{i:02}.json.gz')
        for j,(old,pt) in enumerate(zip(a['points'],b['points'])):
            t = next((t for t,(x,y) in enumerate(zip(old['actions'],pt['actions'])) if x!=y),None)
            if t is None:
                continue
            k = next(k for k,w in enumerate(old['windows']) if w['t']+len(w['ticks'])>t)
            u,v = old['windows'][k],pt['windows'][k]
            start = u['t']-t
            cue = V.cue(u)
            direct = bool(cue and start==cue[0] and u['t']==v['t'] and
                         u['pre'][-start]==v['pre'][-start])
            changes.append(dict(i=i,j=j,k=k,t=t,direct=direct,lead=start,
                legal=[w['credit'][k]['legal'] for w in (old,pt)]))
            break
    net = sum(c['legal'][1]-c['legal'][0] for c in changes if c['direct'])
    lost = sum(c['k']==0 and c['legal']==[True,False] for c in changes)
    a,b = base['stats'],new['stats']
    ok = net>=2 and not lost and b['total']>a['total'] and b['median']>=a['median']
    right = [stats(B.ROOT,'early'),stats(ROOT,'edit')]
    print(a,b,net,lost,[(sum(x[2] for x in z),len(z)) for z in right],new['coverage']['reply_rate'],ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),controls=_hash(B.ROOT/'early.json'),
        report=_hash(ROOT/'edit.json'),right=right,changes=changes,net=net,lost=lost,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
