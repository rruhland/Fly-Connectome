"""Native lateral games with TT758, collecting public outgoing sightings for learning."""
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

from . import tt759_wide_transfer as X
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

W,B = X.W,X.B
P,T,S,R = W.P,B.T,W.S,B.R
ROOT = Path('artifacts/tt761_lateral_play')
PLAN = ROOT/'protocol.json'
SOURCES = {'closing':P.ROOT,'replication':B.ROOT}


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(W.__file__),Path(P.__file__),Path(R.__file__),P.H.MODEL,
             W.PLAN,W.ROOT/'summary.json',X.PLAN,X.ROOT/'summary.json']
    assert _read(W.ROOT/'summary.json')['stats']['both']['advance']
    s = _read(X.ROOT/'summary.json')['stats']['both']
    assert s['legal'][1]>max(s['legal'][::2]) and s['lost'][1]==0
    cases,decks = [],{}
    for name,folder in SOURCES.items():
        files.extend([folder/'protocol.json',folder/'summary.json'])
        decks[name] = _read(folder/'protocol.json')['deck']
        prior = _read(folder/'summary.json')['results']['frozen']
        for i,card in enumerate(decks[name]['assessment']):
            if card['exposure']!='lateral':
                continue
            f = folder/f'frozen-{i:02}.json.gz'
            assert _hash(f)==prior['files'][i]
            files.append(f)
            cases.append(dict(name=name,i=i,base=str(f),cost=prior['scores'][i]+5))
    assert len(cases)==24
    _write(PLAN,dict(jobs=W.V.assign(cases),decks=decks,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Full native lateral assignments from TT754 and TT756. Trigger TT758 on every '
        'receipt including first, apply same bounded solution for reach or brake. No role, '
        'card or future observations provided. Record post-departure camera data. Recompute '
        'actions and native outcomes, check first arrival identity. Development only.',
        gate='Support if pooled median and total improve vs TT754 motor, no extra immediate '
        'failures, and at least one panel improves both median and total. Require higher '
        'median and total on both for replication. Report first changed awards.'))


class Motor(P.Motor):
    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        role = 'hold'
        if W.flagged(x):
            feature = W.feature(self,x,q,prev,ref,d)
            role,u = W.response(self,*feature)
            if u is not None:
                d = d+u
        return d,dict(e,role=role)


class Player(P.Player):
    def command(self,x,q,ref,stride,lo,hi):
        u = super().command(x,q,ref,stride,lo,hi)
        if self.windows and x is not None and x[4]>.85:
            self.windows[-1].setdefault('outgoing',[]).append([self.tick-1,x.tolist()])
        return u


def path(c):
    return ROOT/f"{c['name']}-{c['i']:02}.json.gz"


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def run(part):
    p = check()
    S.C.worker([part])
    S.M.WORLD[0][0].max_steps = 1000000
    model = Motor()
    for c in p['jobs'][part]:
        deck,i = p['decks'][c['name']],c['i']
        f = path(c)
        if f.exists():
            z = _read(f)
            assert z['complete'] and z['protocol']==_hash(PLAN)
            continue
        start = process_time()
        mem = P.Memory('frozen')
        z = dict(protocol=_hash(PLAN),case=c,points=[],returns=0,complete=False)
        while not z['complete']:
            j = len(z['points'])
            card,shot = S.match.serve(deck,i,j)
            pt = T.point(card,shot,j,z['returns'],model,mem)
            assert pt['reason']!='timeout'
            z['points'].append(pt)
            z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'])
            S.match.verify_stream(z,deck,i)
        z['cpu'] = process_time()-start
        _write(f,z)
        print(f.name,z['returns'],round(z['cpu'],1),flush=True)


def audit(c,p,m):
    z = _read(path(c))
    old = _read(Path(c['base']))
    assert z['complete'] and z['protocol']==_hash(PLAN) and z['case']==c
    assert S.match.verify_stream(z,p['decks'][c['name']],c['i'])==z['returns']
    def opening(game):
        return next(T.A.receipts.pair_result(pt,0)['incoming'] for pt in game['points'] if pt['credit'])
    assert opening(z)==opening(old)
    counts = Counter()
    mem = P.Memory('frozen')
    changed = None
    n = 0
    for j,pt in enumerate(z['points']):
        st = R.W.W.native_stats(pt['events'])
        n = R.W.W.validate_record(dict(stats=st),pt,n)['closing']
        _,mem = P.replay(pt,m,mem,audit=True)
        outcomes = rally_outcomes(pt['events'])
        for k,(y,v,w) in enumerate(zip(outcomes,pt['credit'],pt['windows'],strict=True)):
            assert y['reward']==float(v['legal'])
            role = v['eligibility']['role']
            counts[role] += 1
            counts['answers'] += int(y['powered'])
            counts['outgoing'] += int(bool(w.get('outgoing')))
            if role!='hold' and changed is None:
                prior = old['points'][j]
                t = w['t']+10
                assert prior['actions'][:t]==pt['actions'][:t] and w['ticks'][:11]==prior['windows'][k]['ticks'][:11]
                changed = dict(j=j,k=k,role=role,before=prior['credit'][k]['legal'],after=v['legal'])
    if changed is None:
        assert [pt['actions'] for pt in old['points']]==[pt['actions'] for pt in z['points']]
    assert n==z['returns']
    return dict(case=c,old=old['returns'],new=n,changed=changed,counts=counts,cpu=z['cpu'],
                file=_hash(path(c))),z


def report():
    p,m = check(),Motor()
    cases = sorted(sum(p['jobs'],[]),key=lambda c:(c['name'],c['i']))
    rows,games = zip(*(audit(c,p,m) for c in cases))
    s = {}
    for name in [*SOURCES,'all']:
        sub = [r for r in rows if name=='all' or name==r['case']['name']]
        a,b = [R.brief([r[key] for r in sub]) for key in ('old','new')]
        counts = sum((r['counts'] for r in sub),Counter())
        s[name] = dict(old=a,new=b,improves=R.beats(b,a),counts=counts)
        print(name,a,b,counts)
    ok = s['all']['improves'] and b['zeros']<=a['zeros'] and any(s[k]['improves'] for k in SOURCES)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,geometry=R.geo.study(games),
        support=ok,replicated=ok and all(s[k]['improves'] for k in SOURCES),cpu=sum(r['cpu'] for r in rows)))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with P.M.context(),P.C.context(),P.context(),patch.object(T,'Player',Player):
            report() if cmd=='report' else run(int(cmd))
