"""Replace one far response after a steep legal stroke on each eligible TT1286 start."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1456_high_practice as D
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1457_high_supply')
K, S = D.K, D.S
T, C, O = K.T, K.C.S, K.T.O


def assignments():
    for i,h in enumerate(_read(K.C.ROOT/'prior.json')['files']):
        f = K.C.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        candidates = []
        for j,p in enumerate(g['points']):
            if p['card']['id'] in (6801,15284):
                continue
            hits = [e for e in p['events'] if e.get('collider')=='learner_racket']
            for k,e in enumerate(hits,1):
                if k<len(p['windows']) and e['velocity'][2]>3.8:
                    candidates.append((e['velocity'][2], j, k, e))
        if candidates:
            vz,j,k,e = max(candidates)
            yield dict(i=i,f=str(f),digest=h,j=j,k=k,departure=e)


def trial(a,m,arm,r):
    g = _read(Path(r['f']))
    j,k = r['j'],r['k']
    pt = g['points'][j]
    mem = T.T.Memory('carry',g['start'])
    for earlier in g['points'][:j]:
        for c in earlier['credit']:
            mem.update(c['eligibility'],c['legal'])
    actor = T.T.Y.Player(m,mem)
    wide,rig,stride,lo,hi = T.S.M.WORLD[0][1]
    eye = O.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(T.S.C.NEAR.source.PLAN)['ready'])
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    tape = []
    trigger = None
    for i in range(len(pt['actions'])+200):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(i,wide,q)
        u = actor.command(x,q,ref,stride,lo,hi)
        if i<r['departure']['step']:
            assert u.tolist()==pt['actions'][i],i
        if len(actor.windows)==k+1 and trigger is None and K.cue(x):
            trigger = i
            saved = O.save(a)
            edit = K.block(K.goal(arm,x),ref,m.limits,1)
        tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        actor.hear([e['side'] for e in info['events'] if e['kind']=='legal_return'])
        ref = np.clip(ref+stride*u,lo,hi)
        if end or len(actor.updates)>k:
            break
    else:
        raise AssertionError('missing terminal')
    assert T.digest_json(r['departure']) in [T.digest_json(e) for e in a.events], (r['departure'],a.events[-4:])
    d = a.point_placements()['delivered']
    out = dict(launch=pt['card']['id'],trigger=trigger,windows=actor.windows,tape=tape,
               placements=a.point_placements(),events=list(a.events),matched=None)
    if len(d)<=k:
        assert trigger is None
        return out
    expected = next((w['t']+l for w in actor.windows[k:k+1] for l,p in enumerate(w['ticks'])
                     if K.cue(p['x'])),None)
    assert trigger==expected
    out.update(prior=d[k]['near_landed'],hit=d[k]['near_contact'] is not None)
    if trigger is not None:
        c = dict(leg=k,arrival=O.A.receipts.arrival(a.events,d[k]))
        base = O.branch(c,saved,np.array(tape[trigger:]))
        assert base['legal']==out['prior'] and base['events']==T.digest_json(out['events'])
        fixed = O.branch(c,saved,edit)
        out['matched'] = dict(base=base,fixed=fixed,commands=edit[:fixed['ticks']].tolist(),
                              events=list(a.events))
    return out


def run():
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    plan = ROOT/'checked.json'
    files = [Path(m.__file__) for m in (D,K,S,T,C,O,T.T)] + [Path(__file__),K.R.rotary.MODEL]
    config = dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
                  rows=list(assignments()),method='TT1456 stopped on third start for CPU cost and '
                  'poor supply. Exclude both TT1435 launches. Highest legal learner exit vz above '
                  '3.8 with an earned reply per TT1286 slot. TT1455 changes only that far reply. '
                  'Native public controller from point start. Same-state prior and fixed TT1435 '
                  'at first cue through award. No continuation. Require four triggers and two '
                  'net gains without losses to extend.')
    if not plan.exists():
        _write(plan,config)
    assert config==_read(plan) and len(config['rows'])==8
    T.S.C.worker([1])
    a = T.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,arm = T.T.motor('prior'),K.R.rotary.Arm()
    for r in config['rows']:
        f = ROOT/f"slot-{r['i']:02}.json.gz"
        if f.exists():
            continue
        k = r['k']
        def draw(card,leg,*args):
            return (S.draw if leg==k else C.draw)(card,leg,*args)
        def choose(p,*args):
            return (S.choose if p.requests[-1]['leg']==k else C.choose)(p,*args)
        with (T.T.course(a),C.enabled(a),T.S.C.NEAR.local.partner.enabled([]),
              patch.multiple(C.S,draw=draw,choose=choose)):
            z = trial(a,m,arm,r)
        _write(f,dict(**z,protocol=_hash(plan)))
        print(r['i'],z['launch'],z['trigger'],z.get('prior'),z['matched'] and z['matched']['fixed']['legal'],
              round(process_time()-start,1),flush=True)


if __name__=='__main__':
    run()
