"""CL418. Simulate each preceding movement all the way to the recorded decision time."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import shared_preparation as study,reach_window_prefix as prefix
from .shared_preparation import old,phase,paths,digest,_write
from .reach_window_prefix import _read

ROOT = Path('artifacts/cl418_continuation')
STAGES = (1/3,2/3,1.)


def key(r):
    return r['player'],r['launch'],r['leg']


def sources(files):
    common,low = {},{}
    for slot in range(4):
        for r in paths.load(files,study.ROOT/f'case-{slot}.json.gz')['rows']:
            common[key(r)] = r['trials']
        for r in paths.load(files,phase.ROOT/f'case-{slot}.json.gz')['rows']:
            low[key(r)] = r['trials']['both']
    for r,p,start in study.cases(files):
        k = key(r)
        trials = common[k]
        base = trials['shared']
        successful = trials['original'] if r['legal'] else low[k]
        assert phase.clean(successful) and base['same'] and not base['blocked'] and not base['paid']
        first = r['first']
        at = round(base['at'])
        assert at==round(successful['at']) and 6<at-first<40
        ref = {v['t']:v['q'] for v in successful['track']}
        target = np.array([ref[at-2],ref[at-1]])
        expert = p['actions'][start:first] if r['legal'] else successful['actions'][:first-start]
        shared = base['actions'][:first-start]
        yield dict(key=k,first=first,start=start,at=at,expert=np.array(expert),shared=np.array(shared),
             target=target,prior=r['legal'],hit=bool(base['hit']),reference=r['reference'][first:first+47],
             check=next(v['q'] for v in base['track'] if v['t']==at-1),control=base['actions'][first-start:]),p


def collect(a,guard,w,long,item,p):
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    def step(cmd):
        _,_,done,limit,_ = a.exchange(cmd,w.W.motor.MP.FAR_COMMAND)
        assert not done and not limit
    for u in p['actions'][:item['start']]:
        step(np.array(u))
    np.testing.assert_array_equal(a.joints[:5],p['obs'][item['start']][2])
    cp = prefix.Checkpoint(a)
    records = []
    for alpha in STAGES:
        cp.restore()
        blocked = []
        sequence = (1-alpha)*item['expert']+alpha*item['shared']
        assert len(sequence)==item['first']-item['start'] and abs(sequence).max()<=.8+1e-12
        for i,u in enumerate(sequence):
            prev = a.joints.copy()
            step(np.clip(u,-.8,.8))
            for left,right,gap in guard.violations(a.data,update=False):
                blocked.append([i+1,str(left),str(right),float(gap)])
        j = item['key'][2]
        assert not a._received_bounce and a._last_hitter==-1
        same = all(w.digest_json(old.event(a.events,kind,side,j))==w.digest_json(old.event(p['events'],kind,side,j))
                   for kind,side in [('legal_return',1),('contact',-1)])
        ref = a.data.ctrl[a._arm_ids[1][2]].copy()
        cut = long.P.cache._Cut.capture(a,())
        assert not cut.received and not long.P.V.table_contact(a.events,item['first'])
        records.append(dict(state=cut.state,q=a.joints.copy(),ref=ref,prev=prev,blocked=blocked,same=same))
    assert records[-1]['same'] and not records[-1]['blocked']
    return records


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1432_long_cut as long
    from scripts.experimental import tt29_arm_clearance as clearance
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    begin = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    files = {plan,ROOT/'PROTOCOL.md',Path(__file__),old.study.game.motor.BANK}
    files.update(Path(m.__file__) for m in (study,prefix,study.plan,phase,old,paths,old.stand,
        w,w.N,w.W,far,long,long.P.cache,long.P.V,clearance,w.G.S.C.speed,old.study.game.cap.opening))
    rows = []
    states = []
    with (old.stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        old.study.game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        guard = clearance.ArmClearance(a.model)
        for item,p in list(sources(files))[slot::4]:
            cuts = collect(a,guard,w,long,item,p)
            states.extend({k:v[k] for k in ('state','q','ref','prev')} for v in cuts)
            rows.append(dict({k:x.tolist() if isinstance(x,np.ndarray) else x for k,x in item.items()},
                         same=[v['same'] for v in cuts],blocked=[v['blocked'] for v in cuts]))
            print(slot,item['key'],rows[-1]['same'],[len(v['blocked']) for v in cuts],flush=True)
    assert len(rows)==3
    dst = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(dst,**{k:np.stack([v[k] for v in states]) for k in states[0]})
    files.add(dst)
    _write(ROOT/f'cuts-{slot}.json.gz',dict(rows=rows,cpu=process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
