"""CL400. Reuse native CL387 physical cuts after checking logged public prefixes."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch
import numpy as np
from . import active_revision as agent,earned_replies as previous
from .earned_replies import cuts,live,job,digest,_read,_write
from .active_revision import ROLES

ROOT = Path('artifacts/cl400_active_revision')


def forecast(player,h,r):
    f,d = live.policy.table.forecast(player,h)
    return f+d@np.array(r['estimate'])


def schedule(panel,player,files):
    model = agent.Regression()
    log = {}
    stream = sorted(row for i in (2*panel,2*panel+1) for row in cuts.points(i,files))
    for i,p,requests in stream:
        for cue,(j,r) in requests.items():
            obs = p['obs'][cue:cue+46]
            _,x,q,b = obs[0]
            initial = forecast(player,dict(x=x,q=q,ref=b),r)
            tick = agent.packet(obs)
            assert tick is not None
            t,fresh,q,ref = tick
            start = perf_counter_ns()
            values = model.read(initial,fresh)
            ns = perf_counter_ns()-start
            label = agent.cam.measurement([v[1] for v in obs])
            if label is not None:
                assert t<label[0] and cue+label[0]<min([v for v in requests if v>cue]+[len(p['obs'])])
            values['later'] = label[1] if label else initial
            key = p['card']['id'],j
            assert key not in log
            log[key] = dict(t=t,q=q.tolist(),ref=ref.tolist(),n=model.n,ns=ns,label=label[0] if label else None,
                values={k:v.tolist() for k,v in values.items()})
            if label:
                model.write(initial,fresh,label[1])
    return log


def generate(player,arm,shift,h,r,meta):
    theta = np.asarray(r['estimate'])
    t = meta['t']
    values = meta['values']
    u = agent.movement(player,arm,shift,np.asarray(values['keep']),theta,h['q'],h['ref'],r['sign'])
    group = [u]
    for k in ROLES[1:]:
        start = perf_counter_ns()
        cmd = agent.revise(player,arm,shift,u,np.asarray(values[k]),t,np.array(meta['q']),
                          np.array(meta['ref']),theta,r['sign'])
        if k=='learn':
            meta['policy'] = perf_counter_ns()-start
        group.append(cmd)
    return np.stack(group)


def run(slot):
    files = {Path(m.__file__) for m in (agent,agent.fast,previous,cuts,cuts.base,live,live.ensemble,
                       live.ensemble.center,job,live.robust,live.robust.method)}
    log = schedule(slot//2,job.motor.Motor(False),files)
    records = {}
    orig = cuts.cases
    def cases(i,handles):
        for v in orig(i,handles):
            records[id(v[4])] = v
            yield v
    def requests(*args):
        return args
    def commands(player,h,args):
        _,p,t,j,r,_ = records[id(args[-1])]
        meta = log[p['card']['id'],j]
        u = generate(*args,meta)
        n = min(46,len(p['actions'])-t,r.get('recovery',t+46)-t)
        np.testing.assert_array_equal(u[0,:n],np.asarray(p['actions'])[t:t+n,:5])
        assert n>meta['t']
        return u
    def save(path,d):
        for r in d['rows']:
            r['measurement'] = log[r['id'],r['leg']]
            assert all(not z['hit'] or z['tick']>r['measurement']['t'] for z in r['outcomes'])
        for f in files|{Path(__file__)}:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.object(cuts,'cases',cases),patch.multiple(job,ROOT=ROOT,source=cuts,requests=requests,commands=commands,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
