"""CL229. Verify a single changed stroke, then measure the following exchange."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import previous_ball as run,arrival_audit as audit
from .previous_ball import ROOT,prior,live,motor,job,digest,_read,_write


class WitnessMotor(motor.Motor):
    """Regenerate the chosen path from its incoming packet, without the action tape."""
    def __init__(self,paths,target,observer):
        super().__init__()
        self.paths = paths
        self.target = target
        self.observer = deepcopy(observer)
        self.leg = 0

    def choose(self,x,q,ref):
        self.leg += 1
        u,j,f = super().choose(x,q,ref)
        if self.leg==self.target['leg']:
            width,z,t,vx,vy,vz = f
            obs = np.array([width,motor.cam.PLANE,z]),np.array([vx,vy,vz]),t
            initial = np.r_[q[:5],ref[:5]]
            group,meta = motor.path.predict(self.paths,obs,initial,self.limits,'learned')
            np.testing.assert_array_equal(group[0],u)
            rank = self.target['alt']
            return group[rank],int(meta[rank,0]),f
        return u,j,f


def study_block(block,inputs,paths):
    from scripts.experimental import tt2054_live_policy as F,tt462_streak_match as match,tt1188_switch_witness as native
    z,rows,games,states,files = inputs
    folder = run.folder(block)
    meta = folder/'fixed.json'
    proof = folder.parent/'prepared.json'
    data = proof.with_suffix('.npz')
    plan = folder/'protocol.json'
    choice = folder/'choices.json'
    geo = folder/'geometry.json'
    files.update([F.BANK,plan,choice,geo,meta,proof,data,Path(native.__file__),Path(run.trace.replay.__file__)])
    p,choices,rec,check = map(_read,(plan,choice,meta,proof))
    assert all(digest(f)==h for f,h in p['pins'].items())
    assert check['data']==digest(data) and check['source']==digest(meta)
    assert check['checker']==digest(run.trace.replay.__file__) and check['replay']==digest(native.__file__)
    assert p['interventions']==rows[4*block:4*block+4] and rec['protocol']==digest(plan)
    assert _read(geo)==_read(live.folder(0,block%4,run.ROLE)/'geometry.json')
    results = {}
    with np.load(F.BANK) as values,np.load(data) as traces:
        tracker = audit.Witness(0,'online')
        bank = dict(values)
        for i,target in enumerate(p['interventions']):
            file = folder/f'fixed-{i:02}.json.gz'
            files.add(file)
            assert digest(file)==rec['files'][i]
            g = _read(file)
            assert g['protocol']==rec['protocol'] and g['complete']
            assert match.verify_stream(g,p['deck'],i)==rec['stats']['scores'][i]
            idx = target['row']
            old = games[target['game']]['points'][target['point']]
            new = g['points'][0]
            assert old['card']==new['card'] and old['shot']==new['shot']
            k = target['leg']
            cue,_ = run.histories.trial.native.capture.index(old,k)
            assert old['actions'][:cue]==new['actions'][:cue]
            assert old['placements']['delivered'][k]['far_contact']==new['placements']['delivered'][k]['far_contact']
            through = 15-int(z['lead'][idx])
            assert old['windows'][k]['pre'][:through]==new['windows'][k]['pre'][:through]
            if not target['alt']:
                assert old['actions']==new['actions'] and old['credit']==new['credit']
            else:
                assert old['actions']!=new['actions']
            assert all(q['legal'] for q in new['credit'][:k])
            tracker.rows = []
            tracker.brain = WitnessMotor(paths,target,states[target['game']])
            decisions = []
            for j,pt in enumerate(g['points']):
                actions,_,_ = audit.audit(pt,traces[f'{i}_{j}'],tracker,'online',F,bank,tracker.brain.limits)
                decisions.extend(actions)
            assert decisions==choices[i]
            assert tracker.rows[k-1]['source']==z['meta'][idx,target['alt'],0]
            results[idx] = new
    return results,rec['cpu']+check['cpu']


def outcome(pt,k,flight):
    r = next((r for r in audit.delivery.point(pt,flight) if r['leg']==k+1),None)
    return dict(current=pt['credit'][k]['legal'],reply=bool(r),next=bool(r and r['paid']),
                hit=bool(r and r['touch']),multi=bool(r and r['change']['multi']),
                repeated=bool(r and r['change']['repeated']),fallback=bool(r and r['choice']>0),
                motion=r['v'] if r else None,certificate=r['check']['atlas'] if r else None)


def grade(rows):
    def totals(key):
        return {name:sum(r[key][name] for r in rows) for name in ('current','reply','next','hit','multi','repeated','fallback')}
    a,b = totals('old'),totals('new')
    gains = Counter()
    for r in rows:
        gains[r['launch']] += int(r['new']['next'])-int(r['old']['next'])
    def changed(save):
        return [r['index'] for r in rows if r['new']['next']==save and r['old']['next']!=save]
    saved = changed(True)
    margin = b['next']-a['next']-max(0,max(gains.values()))
    return dict(n=len(rows),changed=sum(r['rank']>0 for r in rows),old=a,new=b,saved=saved,lost=changed(False),
         margin=margin,uncovered=sum(r['uncovered'] for r in rows),
         restored=sum(r['uncovered'] and r['new']['next'] for r in rows),
         distinct=len({r['launch'] for r in rows if r['index'] in saved}),
         gate=margin>0 and b['reply']>=a['reply'] and b['multi']>=a['multi'])


def report():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt1730_approach_history as opt
    inputs = run.load()
    z,assigned,games,_,files = inputs
    files.update(Path(m.__file__) for m in (audit,audit.delivery,run,opt,job))
    files.add(Path(__file__))
    paths = prior.trial.bank(files,motor.Motor())
    changed = {}
    cpu = 0.
    for block in range(8):
        pts,elapsed = study_block(block,inputs,paths)
        assert not changed.keys()&pts.keys()
        changed.update(pts)
        cpu += elapsed
    rows = []
    for i in np.flatnonzero(z['outcome'][:,0,0]):
        g,j,k = map(int,z['index'][i])
        old = games[g]['points'][j]
        new = changed.get(i,old)
        a = outcome(old,k,opt.flight)
        b = outcome(new,k,opt.flight)
        assert a['current'] and a['reply'] and a['next']==z['outcome'][i+1,0,0]
        rank = next((r['alt'] for r in assigned if r['row']==i),0)
        if not rank:
            assert a==b
        rows.append(dict(index=[g,j,k],launch=old['card']['id'],rank=rank,old=a,new=b,
                         uncovered=not z['outcome'][i+1,:4,0].any()))
    panels = [grade([r for r in rows if r['index'][0]//16==v]) for v in (0,1)]
    return dict(rows=rows,panels=panels,substitute=all(p['gate'] for p in panels),
        opportunity=all(p['distinct']>=2 for p in panels) and sum(p['restored'] for p in panels)>1,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['substitute'],d['opportunity'])
    for p in d['panels']:
        print(p)
