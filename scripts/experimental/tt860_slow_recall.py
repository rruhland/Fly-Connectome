"""Acquire the continued slow movement from older broad camera/body demonstrations."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt767_slow_live as L, tt856_broad_transfer as V, tt850_mixed_consensus as X
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,O,D,P = L.A,L.S,L.O,L.D,V.P
ROOT = Path('artifacts/tt860_slow_recall')
PLAN = ROOT/'protocol.json'
SOURCES = [ROOT.parent/'tt392_mixed_demonstrations/teacher.json.gz']+[
    ROOT.parent/f'tt427_mixed_history/practice-{i}.json.gz' for i in range(1,5)]
ROLES = ('base','early','all')


def source(i):
    return V.ROOT/f'point-{i:02}.json.gz'


def slow(pt):
    for k,c in enumerate(pt['credit']):
        if (c['eligibility'] or {}).get('slow'):
            yield k,pt['windows'][k],c


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (L,V,X,V.M,P,O,D,D.Q,D.F.B,D.F.D.E.T.J)]
    files += [Path(__file__),V.PLAN,X.PLAN,V.M.PLAN,D.BANK,D.F.MODEL,*SOURCES]
    cases = []
    for i in range(12):
        f = source(i)
        files.append(f)
        pt = _read(f)['point']
        for k,w,c in slow(pt):
            cases.append(dict(idx=len(cases),i=i,leg=k,t=w['t'],paid=c['legal'],
                arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])))
    controls = []
    for path in ([X.path(n,i,'trio') for n in range(2) for i in range(12)]+
                 [V.M.path(n,i,'trio') for n in range(4) for i in V.M.indices(4)]):
        files.append(path)
        z = _read(path)
        for j,pt in enumerate(z.get('live',z)['points']):
            for k,w,c in slow(pt):
                controls.append(dict(src=str(path),j=j,k=k))
    assert len(cases)==8 and len(controls)==15
    jobs = [[] for _ in range(4)]
    for j,c in enumerate(sorted(cases,key=lambda z:-z['t'])):
        jobs[j if j<4 else 7-j].append(c)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        jobs=jobs,controls=controls,method='All TT856 slow deliveries. Earlier paid public '
        'camera and encoder histories TT392 then TT427 in archive order. Learn local '
        'ten-drive continuation as in TT766. On slow strokes at +10 only, switch '
        'if nearest new sight is less than half the distance to the nearest old '
        'sight. Distances inspected in development. Regress using new archive '
        'alone on each sight until normal release, preserve readout and actual '
        'joint feedback. Compare TT392 alone, cumulative, no change. Reissue '
        'native suffixes. Check recorded TT848/850 slow commands offline.',
        gate='Require >=3 recoveries across >=2 launches, no loss of three paid '
        'strokes, >=1 more than TT392 alone, no changed commands on the 15 '
        'other slow deliveries. Development only. No online skill claim.'))


def history(r):
    if 'tt392' in r:
        return r['tt392']['x'],r['tt392']['q'],r['tt392']['ref']
    h = r['tt408']['sensor']
    assert all(s['tick']==i for i,s in enumerate(h))
    return tuple([s[key] for s in h] for key in ('camera','q','ref'))


def bank(m):
    samples,labels = [],[]
    counts = []
    fields = {'base':None}
    for f in SOURCES:
        wins = 0
        for r in _read(f)['rows']:
            x,q,ref = history(r)
            q,ref = np.array(q),np.array(ref)
            assert len(q)==len(r['actions'])
            rate = np.diff(ref[:,:5],axis=0)/m.limits[0][:5]
            body = np.c_[q[1:-1,:5],np.diff(q[:-1,:5],axis=0),ref[1:-1,:5]-q[1:-1,:5]]
            drive = rate[1:]+body@m.actor.gain.T
            for d in r['placements']['delivered']:
                if not d['near_landed']:
                    continue
                wins += 1
                for t in range(d['far_contact']['step'],min(d['near_contact']['step']+1,len(q)-10)):
                    if x[t] is not None and x[t][1]<-.5 and x[t][4]<-.85:
                        samples.append(x[t])
                        labels.append(drive[t-1:t+9])
        counts.append([wins,len(samples)])
        if f in (SOURCES[0],SOURCES[-1]):
            fields['early' if f==SOURCES[0] else 'all'] = D.F.D.E.T.J.Prior(
                D.Q.project(samples)/D.Q.SCALE,np.stack(labels))
    assert sum(v[0] for v in counts)==142
    return fields,counts


class Motor(V.M.Motor):
    def free(self,x):
        if self.selected:
            return self.selected.predict(D.Q.project(x)/D.Q.SCALE).reshape(10,5)
        return super().free(x)


class Slow(L.Slow):
    def __init__(self,m,field):
        super().__init__(m)
        self.field = field
        m.selected = None
        self.dist = None

    def command(self,j,x,q,prev,ref,limits):
        if j==10 and self.field and x is not None and x[4]<-.85:
            key = D.Q.project(x)/D.Q.SCALE
            a,b = [float(f.tree.query(key)[0]) for f in (self.model.field,self.field)]
            self.dist = [a,b]
            if 2*b<a:
                self.model.selected = self.field
        return super().command(j,x,q,prev,ref,limits)


def controls(p,m,fields):
    rows = []
    for c in p['controls']:
        g = _read(Path(c['src']))
        pt = g.get('live',g)['points'][c['j']]
        w = pt['windows'][c['k']]
        for role,field in fields.items():
            movement = Slow(m,field)
            delta = []
            for j,v in enumerate(w['ticks']):
                if j<6:
                    continue
                q,prev,ref = map(np.array,(v['q'],w['ticks'][j-1]['q'],v['ref']))
                u = movement.command(j,v['x'],q,prev,ref,m.limits)
                delta.append(int(u.tolist()!=pt['actions'][w['t']+j]))
            rows.append(dict(c,role=role,changed=sum(delta),dist=movement.dist))
    assert not any(r['changed'] for r in rows if r['role']=='base')
    return rows


def live(m,c,field):
    pt = _read(source(c['i']))['point']
    w = pt['windows'][c['leg']]
    start = w['t']+6
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    move = Slow(m,field)
    tape = []
    for t in range(start+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        if t<start:
            u = np.array(pt['actions'][t])
        else:
            if t==start:
                state = O.save(a)
            j = t-w['t']
            if j<=10:
                assert w['ticks'][j]==dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
            u = move.command(j,x,q,prev,ref,(stride,lo,hi))
            if field is None and j<len(w['ticks']):
                assert u.tolist()==pt['actions'][t]
            if t-start<24:
                tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or (t>=start and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    offer = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(offer['legal'],t-start+1,digest)
    if field is None:
        assert c['paid']==replay['legal']
    return dict(tape=tape,replay=replay,release=move.release,dist=move.dist,selected=bool(m.selected))


def path(c):
    return ROOT/f"case-{c['idx']:02}.json.gz"


def run(part):
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    S.C.worker([part])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Motor()
    fields,counts = bank(m)
    print(counts,flush=True)
    if part==0:
        rows = controls(p,m,fields)
        _write(ROOT/'controls.json',dict(protocol=_hash(PLAN),rows=rows,counts=counts))
    for c in p['jobs'][part]:
        f = path(c)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        now = process_time()
        result = {}
        for role in ROLES:
            with (patch.object(S.M.C.core,'draw',P.draw),P.broadened(a),S.C.NEAR.local.partner.enabled([])):
                result[role] = live(m,c,fields[role])
        _write(f,dict(case=c,results=result,protocol=_hash(PLAN),cpu=process_time()-now))
        print(c['idx'],[v['replay']['legal'] for v in result.values()],flush=True)


def report():
    p = _read(PLAN)
    ctrl = ROOT/'controls.json'
    rows = []
    for c in sorted(sum(p['jobs'],[]),key=lambda z:z['idx']):
        f = path(c)
        r = _read(f)
        assert r['protocol']==_hash(PLAN) and r['case']==c
        rows.append(dict(c,cpu=r['cpu'],file=_hash(f),**{k:v['replay']['legal'] for k,v in r['results'].items()}))
    wins = {k:sum(r[k] for r in rows) for k in ROLES}
    gains = [r['i'] for r in rows if r['all'] and not r['paid']]
    lost = sum(r['paid'] and not r['all'] for r in rows)
    changed = sum(r['changed']>0 for r in _read(ctrl)['rows'] if r['role']=='all')
    ok = len(set(gains))>=2 and len(gains)>=3 and not lost and wins['all']>wins['early'] and not changed
    print(wins,gains,lost,changed,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),controls=_hash(ctrl),rows=rows,
          wins=wins,gains=gains,lost=lost,changed=changed,advance=ok))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
