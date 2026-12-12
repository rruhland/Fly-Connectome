"""Test small online additions to the optical slow drive across withheld launch ids."""
from copy import copy
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt904_late_coach as L, tt903_release_audit as R
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

D,S,O,A,P = R.G.D,L.S,L.O,L.A,L.P
ROOT = Path('artifacts/tt906_high_insertion')
PLAN = ROOT/'protocol.json'
ROLES = ('base','paired','rotated')


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(L.ROOT/'summary.json')
    assert s['advance']
    pins = _read(L.PLAN)['pins']
    pins[str(ROOT/'first-protocol.json')] = _hash(ROOT/'first-protocol.json')
    files = [Path(m.__file__) for m in (L,R.G,D,D.Q,D.F.B,D.F.D.E.T.J,R.Q)]
    files += [Path(__file__),L.PLAN,L.ROOT/'summary.json',D.BANK,R.Q.PRIOR]
    for i,h in enumerate(s['files']):
        assert _hash(L.path(i))==h
        files.append(L.path(i))
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,roles=ROLES,cases=_read(L.PLAN)['cases'],
        method='At public TT904 cue on all eleven historical offers, '
        'compare TT888 slow from +10, append paired demonstrations, and '
        'rotate labels by one across demonstrations. Each fit omits all '
        'data sharing the query launch id. Include each successful TT904 '
        'demonstration at offsets zero through ten from takeover with '
        'the actual feedback drive for the next ten ticks. Keep TT888 '
        'release correction. Exact command prefix then live public and '
        'native feedback. Reissue every tape. Diagnostic, no fresh claims.',
        gate='For held launch transfer require at least three net saves vs '
        'concurrent base, at most one lost win and two more than rotation. '
        'Otherwise stop isolated insertion as a high skill.'))


def lessons(m):
    for i,c in enumerate(_read(PLAN)['cases']):
        z = _read(L.path(i))
        if not z['replay']['legal']:
            continue
        h = z['history']
        d,x = [],[]
        for j in range(20):
            v,u = h[14+j:16+j]
            rate = (np.array(u['ref'])-v['ref'])[:5]/m.limits[0][:5]
            body = D.F.B.body(v['q'],h[13+j]['q'],v['ref'])
            d.append(rate+body@m.actor.gain.T)
            if j<=10:
                assert v['x'][4]<-.85
                x.append(v['x'])
        yield c['id'],D.Q.project(x)/D.Q.SCALE,np.stack([d[j:j+10] for j in range(11)])


def augment(m,examples,idx,rotate):
    ids,x,y = zip(*(v for v in examples if v[0]!=idx))
    if rotate:
        y = np.roll(np.stack(y),1,axis=0)
    a = copy(m)
    a.field = D.F.D.E.T.J.Prior(np.vstack([m.field.x,*x]),
                     np.vstack([m.field.y,np.stack(y).reshape(-1,50)]))
    return a,list(ids)


def trial(m,r):
    c = r['case']
    pt = _read(Path(c['origin']))['point']
    start = r['onset']+10
    assert digest_json(pt['actions'][:start])==r['prefix']
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    move = R.G.Slow(m)
    tape = []
    for t in range(start+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        if t<start:
            u = np.array(pt['actions'][t])
        else:
            if t==start:
                state = O.save(a)
                assert L.high(x)
                assert r['history'][-1]==dict(x=x.tolist(),q=q.tolist(),ref=ref.tolist())
            j = t-r['onset']
            u = move.command(j,x,q,prev,ref,(stride,lo,hi))
            if j<30:
                tape.append(u.tolist())
            else:
                assert not u.any()
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or (t>=start and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    offer = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(offer['legal'],t-start+1,digest)
    return dict(tape=tape,replay=replay,release=move.release)


def stats(awards):
    a,b,c = np.array(awards,dtype=bool).T
    save,loss = int(sum(b&~a)),int(sum(a&~b))
    ok = save-loss>=3 and loss<=1 and sum(b)>=sum(c)+2
    return dict(legal=[int(sum(v)) for v in (a,b,c)],save=save,loss=loss,advance=bool(ok))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([3])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = R.Q.Motor(_read(R.Q.PRIOR)['rule'])
    examples = list(lessons(m))
    awards,files,cpu = [],[],0.
    for i,r in enumerate(L.material()):
        c = r['case']
        assert c==p['cases'][i]
        f = path(i)
        if not f.exists():
            now = process_time()
            u,ids = augment(m,examples,c['id'],False)
            v,check = augment(m,examples,c['id'],True)
            assert ids==check and c['id'] not in ids
            results = []
            for model in (m,u,v):
                with (patch.object(P,'family',L.FAMILIES[c['group']]),S.C.NEAR.local.partner.enabled([]),
                      P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                    results.append(trial(model,r))
            _write(f,dict(case=c,protocol=_hash(PLAN),prefix=r['prefix'],ids=ids,
                          results=results,cpu=process_time()-now))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==c and z['prefix']==r['prefix']
        awards.append([v['replay']['legal'] for v in z['results']])
        files.append(_hash(f))
        cpu += z['cpu']
        print(i,awards[-1],round(cpu,1),flush=True)
    print(stats(awards))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,
        awards=awards,stats=stats(awards)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
