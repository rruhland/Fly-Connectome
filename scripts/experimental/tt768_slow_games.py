"""Whole native games with a direct sensor-indexed movement on slow arrivals."""
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt767_slow_live as L, tt754_report as R
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

P,T,S,B = L.P,L.P.T,L.S,L.J.F
ROOT = Path('artifacts/tt768_slow_games')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    L.check()
    src = L.ROOT/'summary.json'
    assert _read(src)['stats']['advance']
    files = [Path(__file__),Path(L.__file__),Path(L.D.__file__),Path(P.__file__),Path(T.__file__),
             L.D.BANK,L.D.PLAN,L.PLAN,src,P.H.MODEL,B.PLAN,B.ROOT/'summary.json']
    prior = _read(B.ROOT/'summary.json')['results']['frozen']
    cases = []
    for i,h in enumerate(prior['files']):
        f = B.ROOT/f'frozen-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        slow = any(L.trigger(w['ticks'][6]['x']) for pt in _read(f)['points'] for w in pt['windows'])
        cases.append(dict(i=i,cost=prior['scores'][i]+12 if slow else 1,slow=slow))
    _write(PLAN,dict(jobs=L.V.assign(cases),deck=_read(B.PLAN)['deck'],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT756 historical 24 complete assignments in native play. Change TT754 fixed '
        'only if projected time >12.2 controls at +6, in which case TT767 direct field. '
        'No game or shot metadata in player. Keep unchanged games only after checking '
        'every decision and command window. Collect outgoing packets on new games. '
        'Compare native credits and exact first changes against TT767. No learning claim.',
        gate='Require median and total higher than TT756 and TT710, <=1 zero, no first '
        'change net loss and >=99% TT478 replies. Report split by assignment.'))


class Movement:
    def __init__(self,m,mem):
        self.m,self.mem = m,mem
        self.slow = None
        self.choice = None

    def step(self,j,x,q,prev,ref,limits):
        if j==6 and L.trigger(x):
            self.slow = L.Slow(self.m)
        if self.slow:
            u = self.slow.command(j,x,q,prev,ref,limits)
            self.choice = dict(slow=True,release=self.slow.release)
            return u
        if j<=10 and x is not None and x[4]<-.85:
            self.d = self.m.policy.read(j,x)[0]
            if j==10:
                self.d[10:],self.choice = self.m.readout(self.mem,x,q,prev,ref,self.d[10:])
        if j>=20:
            return np.zeros(6)
        return self.m.actor.act('optical',self.d[j],q,prev,ref,limits)


class Player(P.Player):
    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
        if self.active is None and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            self.active = dict(start=self.tick,expired=False,motion=Movement(self.model,self.memory))
            self.windows.append(dict(t=self.tick,memory=digest_json(self.memory.state()),
                                     pre=list(self.history),ticks=[]))
        a,v = self.active,u
        if self.windows and x is not None and x[4]>.85:
            self.windows[-1].setdefault('outgoing',[]).append([self.tick,x.tolist()])
            if a:
                a['expired'] = True
        if a is not None and not a['expired']:
            v = a['motion'].step(self.tick-a['start'],x,q,self.past,ref,(stride,lo,hi))
            a['choice'] = a['motion'].choice
            self.windows[-1]['ticks'].append(packet)
        self.history.append(packet)
        self.changed += int(max(abs(v-u))>=.025)
        self.past = q.copy()
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def verify(pt,m,mem):
    y = rally_outcomes(pt['events'])
    for w,c,award in zip(pt['windows'],pt['credit'],y,strict=True):
        assert w['t']==c['onset'] and award['reward']==float(c['legal'])
        assert w['memory']==digest_json(mem.state())
        prev = np.array(w['pre'][-1]['q'])
        move = Movement(m,mem)
        for j,v in enumerate(w['ticks']):
            q,ref = np.array(v['q']),np.array(v['ref'])
            u = move.step(j,v['x'],q,prev,ref,m.limits)
            assert u.tolist()==pt['actions'][w['t']+j]
            prev = q
        assert move.choice==c['eligibility'] and move.choice is not None
        mem.update(move.choice,c['legal'])


def run(part):
    p = T.check()
    S.C.worker([part])
    S.M.WORLD[0][0].max_steps = 1000000
    m = L.D.Field()
    for task in p['jobs'][part]:
        i = task['i']
        f = T.path('field',i)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        src = B.ROOT/f'frozen-{i:02}.json.gz'
        mem = P.Memory('frozen')
        z = dict(protocol=_hash(PLAN),role='field',index=i,points=[],returns=0,
                 complete=False,source=_hash(src),reuse=not task['slow'])
        if z['reuse']:
            old = _read(src)
            for pt in old['points']:
                verify(pt,m,mem)
                assert not any(c['eligibility'].get('slow') for c in pt['credit'])
            z.update(points=old['points'],returns=old['returns'],complete=old['complete'])
            S.match.verify_stream(z,p['deck'],i)
        while not z['complete']:
            j = len(z['points'])
            card,shot = S.match.serve(p['deck'],i,j)
            pt = T.point(card,shot,j,z['returns'],m,mem)
            assert pt['reason']!='timeout'
            z['points'].append(pt)
            z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'])
            S.match.verify_stream(z,p['deck'],i)
        z['cpu'] = process_time()-start
        _write(f,z)
        print(part,i,z['returns'],z['reuse'],round(z['cpu'],1),flush=True)


def report():
    p = T.check()
    m = L.D.Field()
    counts = Counter()
    games,files,changes = [],[],[]
    paired = {}
    for name,h in _read(L.ROOT/'summary.json')['files'].items():
        f = L.ROOT/name
        assert _hash(f)==h
        r = _read(f)
        c = r['case']
        paired[c['i'],c['j'],c['k']] = r
    for i in range(24):
        f = T.path('field',i)
        z = _read(f)
        donor = B.ROOT/f'frozen-{i:02}.json.gz'
        old = _read(donor)
        assert z['source']==_hash(donor) and z['complete'] and z['protocol']==_hash(PLAN)
        assert S.match.verify_stream(z,p['deck'],i)==z['returns']
        n,change = 0,None
        mem = P.Memory('frozen')
        for j,pt in enumerate(z['points']):
            verify(pt,m,mem)
            stats = R.W.W.native_stats(pt['events'])
            n = R.W.W.validate_record(dict(stats=stats),pt,n)['closing']
            if j==0:
                assert T.A.receipts.pair_result(pt,0)['incoming']==T.A.receipts.pair_result(old['points'][0],0)['incoming']
            for k,(w,c,y) in enumerate(zip(pt['windows'],pt['credit'],rally_outcomes(pt['events']),strict=True)):
                counts['answers'] += int(y['powered'])
                if not c['eligibility'].get('slow'):
                    continue
                counts['slow'] += 1
                counts['paid'] += int(c['legal'])
                if change is None:
                    r = paired[i,j,k]
                    prev = old['points'][j]
                    t = w['t']+6
                    assert pt['actions'][:t]==prev['actions'][:t]
                    assert w['pre']+w['ticks'][:7]==r['history'][:21]
                    length = min(len(r['tape']),len(w['ticks'])-6)
                    assert length>0 and pt['actions'][t:t+length]==r['tape'][:length]
                    assert c['legal']==r['replay']['legal']
                    change = dict(i=i,j=j,k=k,before=prev['credit'][k]['legal'],after=c['legal'])
        assert n==z['returns'] and z['reuse']==(change is None)
        if change is None:
            assert z['points']==old['points']
        else:
            changes.append(change)
        games.append(z)
        files.append(_hash(f))
    r = {k:R.brief(v['scores']) for k,v in _read(B.ROOT/'summary.json')['results'].items()}
    r['field'] = s = R.brief([g['returns'] for g in games])
    for entry in r.values():
        entry['split'] = {a:R.brief([v for v,b in zip(entry['scores'],p['deck']['assessment'])
                                      if b['exposure']==a]) for a in ('compact','lateral')}
    gain = sum(int(v['after'])-int(v['before']) for v in changes)
    ok = (all(R.beats(s,r[k]) for k in ('drive','frozen')) and s['zeros']<=1 and gain>=0
          and counts['answers']>=.99*s['total'])
    print(s,counts,gain,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=r,advance=ok,files=files,
        counts=counts,changes=changes,geometry=R.geo.study(games),cpu=sum(g['cpu'] for g in games)))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with P.M.context(),P.C.context(),P.context(),patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Player=Player):
            report() if cmd=='report' else run(int(cmd))
