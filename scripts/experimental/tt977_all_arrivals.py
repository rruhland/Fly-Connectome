"""Counterfactual trial at every earlier TT969 arrival, including all prior failures."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt976_phase_learning as T
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

B,Y,G,S = T.B,T.Y,T.G,T.G.S
A = B.V.A
O,K = A.O,A.J.K
ROOT = Path('artifacts/tt977_all_arrivals')
PLAN = ROOT/'protocol.json'


def samples(pt,k,gain):
    w = pt['windows'][k]
    prev = w['pre'][-1]['q']
    data = []
    for j,r in enumerate(w['ticks']):
        key,fb = T.observe(r['x'],r['q'],prev,r['ref'],gain)
        if key is not None:
            data.append(T.R.record(key,fb+pt['actions'][w['t']+j][:5]))
        prev = r['q']
    return data


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    assert not s['advance'] and all(c['legal'][0] for c in s['changes'])
    files = [Path(__file__),T.PLAN,T.BANK,T.ROOT/'bank.json',T.ROOT/'summary.json',Path(K.B.__file__)]
    jobs = []
    for i in p['indices']:
        f = B.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==_read(B.ROOT/'prior.json')['files'][i]
        files.append(f)
        jobs.append(str(f))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],jobs=jobs,
        method='TT976 first change always on a won baseline shot. '
        'Reissue the same phase policy on every one of the 65 TT969 '
        'prior approaches in the same first 12 games. Use the actual '
        'earlier prior stream as phase, timing and skill history. '
        'Before each onset fork, keep public feedback live through '
        'the swing and verify the alternative command suffix by '
        'reissue. Restore the original prefix before any new fork. '
        'Score paired gains, losses, opening interventions. This is '
        'a post hoc causal audit, no extension or hyperparameter tuning.',
        decision='Report all held-prefix outcomes regardless of changes. '
        'A positive shot effect would motivate investigating a general '
        'mechanism to protect established skills. Keep the original '
        'TT976 decision and do not deploy.'))


def play(a,obs,m,mem,pt,k,saved,eye,prev,ref):
    wide,rig,stride,lo,hi = obs
    clone = K.B.clone(eye,wide,rig)
    w = pt['windows'][k]
    m.pre = w['pre']
    move = T.Select(m,mem)
    tape = []
    active = True
    for j in range(170):
        q = a.joints.copy()
        _,x,_,_,_ = clone.step(w['t']+j,wide,q)
        if j==0:
            assert x.tolist()==w['ticks'][0]['x'] and q.tolist()==w['ticks'][0]['q']
        if x is not None and x[4]>.85:
            active = False
        if active:
            u = move.step(j,x,q,prev,ref,(stride,lo,hi))
            tape.append(u.tolist())
        else:
            u = np.zeros(6)
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    h = K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    expected = digest_json(a.events)
    replay = O.branch(dict(leg=k,arrival=h),saved,np.array(tape))
    assert (replay['events'],replay['ticks'])==(expected,j+1)
    O.load(a,saved)
    first = next((i for i,(u,v) in enumerate(zip(tape,pt['actions'][w['t']:])) if u!=v),None)
    return dict(k=k,old=pt['credit'][k]['legal'],tape=tape,replay=replay,first=first)


def path(i):
    return ROOT/f'trial-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with np.load(T.BANK) as data:
        T.library = T.R.Library(data['rows'])
    S.C.worker([slot])
    a,obs = S.M.WORLD[0]
    wide,rig,stride,lo,hi = obs
    a.max_steps = 1000000
    m = Y.motor('early')
    log = []
    for i,name in enumerate(p['jobs']):
        g = _read(Path(name))
        todo = i%3==slot and not path(i).exists()
        start = process_time()
        mem = T.Memory('carry',dict(g['start'],phase=log))
        rows = []
        for l,pt in enumerate(g['points']):
            with patch.object(G,'Memory',T.Memory),Y.course(a),S.C.NEAR.local.partner.enabled([]):
                if todo:
                    a.launch(pt['shot'],card=pt['card'])
                    a.partner.reset(seed=pt['card']['seed'])
                    eye = K.B.W.A.roi.observer(rig,a.control_dt,False,wide)
                    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
                    t = 0
                for k,c in enumerate(pt['credit']):
                    w = pt['windows'][k]
                    state = mem.state()
                    state.pop('phase')
                    assert digest_json(state)==w['memory']
                    if todo:
                        while t<w['t']:
                            prev = a.joints.copy()
                            eye.step(t,wide,prev)
                            u = np.array(pt['actions'][t])
                            end,cap,_ = O.advance(a,u)
                            assert not end and not cap
                            ref = np.clip(ref+stride*u,lo,hi)
                            t += 1
                        rows.append(dict(j=l,**play(a,obs,m,mem,pt,k,O.save(a),eye,prev,ref)))
                    mem.update(c['eligibility'],c['legal'])
                    if c['eligibility']:
                        mem.phase.learn(samples(pt,k,m.actor.gain),c['legal'])
        log = mem.phase.log
        if todo:
            print(i,len(rows),sum(r['replay']['legal']-r['old'] for r in rows),flush=True)
            _write(path(i),dict(protocol=_hash(PLAN),cpu=process_time()-start,rows=rows))


def report():
    files,rows,cpu = [],[],0.
    for i,f in enumerate(_read(PLAN)['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN)
        files.append(_hash(path(i)))
        g = _read(Path(f))
        assert len(z['rows'])==g['returns']+1
        rows.extend(z['rows'])
        cpu += z['cpu']
    def summary(rows):
        return dict(n=len(rows),gains=sum(not r['old'] and r['replay']['legal'] for r in rows),
            losses=sum(r['old'] and not r['replay']['legal'] for r in rows),
            changed=sum(r['first'] is not None for r in rows))
    result = dict(all=summary(rows),opening=summary([r for r in rows if not r['k']]))
    print(result,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,result=result))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
