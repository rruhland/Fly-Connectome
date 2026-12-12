"""Verify TT952 training movements with public observation and independent command reissue."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt952_tolerant_coach as Q
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S = Q.A,Q.S
O,K = A.O,A.J.K
ROOT = Path('artifacts/tt953_early_proof')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Q.PLAN)
    s = _read(Q.ROOT/'summary.json')
    assert s['advance'] and s['when']=='early' and s['which']==1
    files = [Path(__file__),Path(Q.__file__),Q.PLAN,Q.ROOT/'summary.json',Path(O.__file__)]
    for i,h in enumerate(s['files']):
        f = Q.path(i)
        assert _hash(f)==h
        files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='Take each TT952 early teacher success selected by '
        'six perturbations. Include successes with low held stability. '
        'Restore original commands before the early public camera '
        'packet, from there read actual joint positions and issue '
        'the fixed feedback drive until visible departure or 32 controls. '
        'Compare the identical arrival and independent full court '
        'reissue to the actual original loss. No hindsight teaching '
        'in the learner. This tests movement availability only.',
        gate='Require at least seven of the eight available legal '
        'movements verified and all five robust cases. No assignment '
        'in this test may provide a lesson to itself in future '
        'transfer evaluations. Record any unequal arrival separately.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def point(a,m,pt,c,d):
    k = c['k']
    w = pt['windows'][k]
    n = Q.lead(w)
    t0 = w['t']-n
    assert n==c['lead'] and not pt['credit'][k]['legal']
    _,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = K.B.W.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    tape,history = [],[]
    active = True
    for t in range(t0+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
        if t0-1<=t<t0+32:
            history.append(packet)
        if t<t0:
            u = np.array(pt['actions'][t])
        else:
            j = t-t0
            if not j:
                assert history==w['pre'][-n-1:][:2] and x[4]<-.85 and x[1]<=.10
                saved = O.save(a)
            if j>=len(d) or (x is not None and x[4]>.85):
                active = False
            u = m.actor.act('optical',d[j],q,prev,ref,(stride,lo,hi)) if active else np.zeros(6)
            if active:
                tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or (t>=t0 and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    arrival = K.B.W.A.receipts.arrival
    expected = arrival(pt['events'],pt['placements']['delivered'][k])
    got = arrival(a.events,a.point_placements()['delivered'][k])
    events = digest_json(a.events)
    label = O.rally_outcomes(a.events)[k]['legal']
    replay = O.branch(dict(leg=k,arrival=got),saved,np.array(tape))
    assert (replay['events'],replay['legal'],replay['ticks'])==(events,label,t-t0+1)
    return dict(t0=t0,tape=tape,prefix=digest_json(pt['actions'][:t0]),history=history,
                expected=expected,receipt=got,replay=replay)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    for i,c in enumerate(p['cases']):
        if i%3!=slot:
            continue
        z = _read(Q.path(i))['rows']['early']
        if not z['n']:
            continue
        f = path(i)
        if not f.exists():
            t = process_time()
            family = A.R.family if c['job']['tag']=='trio' else A.G.Z.family
            with A.G.context(a),A.patch.object(A.P,'family',family),S.C.NEAR.local.partner.enabled([]):
                r = point(a,m,A.episode(c['job']),c,np.array(z['drives'][z['index']]))
            _write(f,dict(protocol=_hash(PLAN),case=c,cpu=process_time()-t,**r))
        r = _read(f)
        assert r['protocol']==_hash(PLAN) and r['case']==c
        print(i,c['idx'],r['expected']==r['receipt'],r['replay']['legal'],round(r['cpu'],1),flush=True)


def report():
    solved,stable,files,cpu = [],[],{},0.
    for i,c in enumerate(_read(PLAN)['cases']):
        z = _read(Q.path(i))['rows']['early']
        if not z['n']:
            continue
        f = path(i)
        files[str(i)] = _hash(f)
        r = _read(f)
        assert r['protocol']==_hash(PLAN) and r['case']==c
        assert r['replay']['commands']==digest_json(r['tape'])
        if r['expected']==r['receipt'] and r['replay']['legal']:
            solved.append(c['idx'])
            if z['score'][1]>=9:
                stable.append(c['idx'])
        cpu += r['cpu']
    ok = len(solved)>=7 and len(stable)==5
    print(solved,stable,ok,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,solved=solved,stable=stable,advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
