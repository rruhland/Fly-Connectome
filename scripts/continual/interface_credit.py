"""CL648. Cross measurement timing with source activity at fixed movements."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import interleaved_play as job, issued_action as bus
from .interleaved_play import live,worker,digest,drop
from .motor_bridge import history

ROOT = Path('artifacts/cl648_interface_credit')
CLOCKS = ('current','quantized','held')


def sensor(q,mode):
    if mode=='current':
        return q
    z = bus.pulses.sensor.encoder(q)
    if mode=='held':
        return z[np.maximum(0,np.arange(len(z))//2*2-1)]
    assert mode=='quantized'
    return z


def table(files):
    agent = job.Baseline('carry',live.base.fit.load(files),files)
    agent.player.memory.read = lambda key:np.zeros((46,5))
    games = worker._read(job.CONTROL)['games']
    for i,g in enumerate(games):
        agent.begin((-1,1)[i%2])
        rows = []
        for p in g['points']:
            agent.point()
            for (receipt,x,q,r),u in zip(p['obs'],p['actions'],strict=True):
                cmd = agent.step(receipt,x,np.array(q),np.array(r))
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                rows.append((q[:5],r[:5],u[:5]))
        assert agent.requests==g['requests'] and agent.player.memory.n==g['history']
        if i>=job.PREFIX:
            segments = []
            for req in g['requests']:
                t = req['tick']
                segments.append(tuple(np.asarray(rows[t:min(t+46,req.get('recovery',len(rows)))]).transpose(1,0,2)))
            yield segments


def bounce(bank,i,files):
    q,r,u = [],[],[]
    class Trace(drop.Joint):
        def observe(self,sample,ref,learn):
            q.append(np.array(sample[:5]))
            r.append(np.array(ref[:5]))
            super().observe(sample,ref,learn)

        def record(self,a):
            u.append(np.array(a[:5]))
            super().record(a)
    with patch.object(drop,'Joint',Trace):
        model,_,d = job.transition(bank,i,files)
    raw = np.asarray([v[1] for v in d['record']['history'][:len(q)]])
    np.testing.assert_array_equal(sensor(raw,'held'),q)
    assert len(q)==len(u)
    return model.full(),[(raw,np.asarray(r),np.asarray(u))]


def errors(segments,mode,stride,coefs):
    groups = {3:[],4:[]}
    moving,repeated = 0,0
    for raw,ref,u in segments:
        q = sensor(raw,mode)
        state = history(q,u,ref,stride)
        changes = (np.diff(q,axis=0)!=0).any(axis=1)
        for j in range(4,len(q)):
            w = changes[j-4:j]
            if w.any():
                moving += 1
                repeated += int(not w.all())
        for h,rows in groups.items():
            x = np.concatenate((((ref[h:]-ref[:-h])/(h*stride))[:,None],
                              state[h:,:3],state[:-h]),axis=1)
            pred = np.einsum('bq,tqj->btj',coefs[:,h-1],x)
            rows.append((pred-u[None,:-h])**2)
    return moving,repeated,np.stack([np.concatenate(v,axis=1).sum(axis=(1,2)) for v in groups.values()]),[
            sum(a.shape[1]*5 for a in v) for v in groups.values()]


def cell(data,mode,stride,coefs,exclude):
    rows = []
    for segments in data:
        m,r,ss,n = errors(segments,mode,stride,coefs)
        rows.append(dict(moving=m,repeated=r,ss=ss.tolist(),n=n))
    ss = np.array([r['ss'] for r in rows])
    n = np.array([r['n'] for r in rows])
    out = []
    for i in range(4):
        mask = (np.arange(len(data))!=i) | (not exclude)
        a = ss[mask][:,:,[0,i+1]].sum(axis=0)
        out.append(dict(by_lag=np.sqrt(a/n[mask].sum(axis=0)[:,None]).tolist(),
                        rms=np.sqrt(a.sum(axis=0)/n[mask].sum()).tolist()))
    wins = sum(r['rms'][1]<r['rms'][0] for r in out)
    rate = sum(r['repeated'] for r in rows)/sum(r['moving'] for r in rows)
    return dict(banks=out,wins=wins,repeat=rate,episodes=rows)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(bus.__file__),Path(bus.pulses.sensor.__file__),
             job.ROOT/'results.json'}
    bank = job.warm(files)
    after,drops = zip(*(bounce(bank,i,files) for i in range(4)))
    coef = np.stack([bank.prior[0],*after])
    cells = {}
    for kind,data in [('table',list(table(files))),('drop',drops)]:
        for mode in CLOCKS:
            c = cells[kind+'_'+mode] = cell(data,mode,bank.stride,coef,kind=='drop')
            print(kind,mode,c['wins'],c['repeat'],np.round([r['rms'] for r in c['banks']],6))
    t,d = cells['table_current'],cells['drop_held']
    natural = t['wins']<=1 and d['wins']>=3
    cadence = natural and cells['table_held']['wins']>=3 and cells['drop_current']['wins']<=1 and (
        t['repeat']<=.1 and d['repeat']>=.9)
    print('cadence',cadence,'natural',natural)
    worker._write(ROOT/'results.json',dict(cells=cells,natural=natural,cadence=cadence,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
