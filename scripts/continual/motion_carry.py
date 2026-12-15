"""CL217. Persistent and transient wrist calibration with missing inputs."""
from pathlib import Path
from time import process_time
import numpy as np
from . import first_motion_score as first, motion_carry_trials as trial
from .first_motion_score import source, practice, learner, motor, digest, _write, _read
from .motion_carry_trials import ROOT

ROLES = ('carry','average','blind','shot','launch','original','oracle','peak','cap','wins','faults')
CONTROL = ('shot','launch','peak','cap')


class Memory:
    def __init__(self,role):
        self.role = role
        self.value = 1.

    def start(self,new):
        if self.role=='shot' or (new and self.role=='launch'):
            self.value = 1.
        return int(np.argmin(abs(learner.GAINS-self.value)))

    def action(self,h,observed):
        if observed is None or self.role in ('blind','original'):
            return h
        return int(np.argmin(abs(learner.GAINS-observed)))

    def write(self,observed,won):
        if observed is None or self.role=='original':
            return
        if (self.role=='wins' and not won) or (self.role=='faults' and won):
            return
        self.value = (self.value+observed)/2. if self.role=='average' else observed


def play(y,signals,launch,role,scales,phase):
    mem = Memory(role)
    path = []
    for j,g in enumerate(scales):
        h = mem.start(not j or launch[j]!=launch[j-1])
        see = phase<0 or j%2!=phase
        key = role if role in ('cap','peak') else 'diverse'
        # Only the selected command prefix supplies encoder evidence.
        obs = signals[key][j,g,h] if see else None
        end = mem.action(h,obs)
        if role=='oracle':
            h = end = g
        paid = y[j,g,h,end,0]
        path.append((h,end))
        mem.write(obs,paid)
    h = mem.start(True)
    if role=='oracle':
        h = 0
    signal = signals[role if role in ('cap','peak') else 'diverse'][0,0,h]
    end = mem.action(h,signal if phase<0 or len(launch)%2!=phase else None)
    return np.asarray(path),[h,end]


def stream(y,signals,launch,phase):
    block = source.blocks(launch)
    j = np.arange(len(launch))
    order = np.array([[1,2,1],[2,1,2],[0,0,0]])[:,block]
    idx = np.concatenate([np.arange(sum(block==k)) for k in range(3)])
    def run(role):
        paths,probe = zip(*(play(y,signals,launch,role,g,phase) for g in order))
        path = np.stack(paths)
        actual = y[j,order,path[:,:,0],path[:,:,1]]
        revisit = [bool(y[0,0,h,k,0]) for h,k in probe[:2]]
        return actual,path,revisit
    games = {k:run(k) for k in ROLES}
    player = games['carry'][0][:2,:,0]
    def score(role):
        actual,path,revisit = games[role]
        def count(mask):
            z = actual[:2,mask]
            return [int(z[...,0].sum()),int(z.all(-1).sum())]
        legal = actual[:2,:,0]
        delta = player.astype(int)-legal.astype(int)
        best = max([0]+[delta[:,launch==k].sum() for k in set(launch)])
        return dict(all=count(j>=0),first=count(idx==0),five=count(idx<5),
                    observed=count((phase<0)|(j%2!=phase)),sham=int(actual[2,:,0].sum()),
                    surprise=revisit,win=int((delta>0).sum()),loss=int((delta<0).sum()),
                    switch_loss=int((delta[:,idx==0]<0).sum()),drop=int(delta.sum()-best),
                    paths=path.tolist())
    stats = {k:score(k) for k in ROLES}
    c = stats['carry']
    ok = {k:bool(stats[k]['drop']>0 and c['all'][1]>=stats[k]['all'][1]) for k in CONTROL}
    return dict(phase=phase,stats=stats,controls=ok,
                passed=all(ok.values()) and c['sham']>=stats['original']['sham'])


def report():
    start = process_time()
    a,_,_,ids,_,files = source.load()
    _,_,q,_,r,_,_,pins = practice.prior.samples()
    files.update(pins)
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path(source.__file__),Path(first.grid.__file__),
                  Path(trial.__file__),Path(motor.__file__),Path(first.__file__),first.ROOT/'results.json'])
    y = np.zeros((116,3,3,3,3),bool)
    seen = []
    cpu = 0.
    for j in range(4):
        for root in (ROOT,first.ROOT):
            data = root/f'trials-{j}.npz'
            meta = data.with_suffix('.json')
            s = _read(meta)
            assert all(digest(k)==v for k,v in s['pins'].items())
            files.update([meta,data])
            with np.load(data) as z:
                limits = z['limits']
                ix = np.searchsorted(a['index'],z['index'])
                np.testing.assert_array_equal(a['index'][ix],z['index'])
                np.testing.assert_array_equal(a['launch'][ix],z['launch'])
                seen.extend(ix)
                if root==ROOT:
                    cpu += s['cpu']
                    y[ix,:,1:] = z['outcome']
                else:
                    y[ix,:,0] = z['outcome']
    assert sorted(seen)==sorted(list(range(len(y)))*2)
    for h in range(3):
        np.testing.assert_array_equal(y[:,:,h,h],a['outcome'][:,:,h])
    order = np.arange(len(q))%9
    models = dict(cap=None,diverse=practice.practice(q,r,order,ids))
    n = motor.OBSERVE
    peak = float(np.quantile(learner.peak(q[ids,order[ids],:n+1]),.95))
    estimates,choices = first.decide(a['q'][:,:,:3,:n+1].reshape(-1,n+1,5),
            np.repeat(a['ref'][:,:,None],3,axis=2).reshape(-1,5),
            a['public'][:,:,:3,:n].reshape(-1,n,5),limits,models,peak)
    estimates['peak'] = learner.GAINS[choices['peak']]
    old = _read(first.ROOT/'results.json')
    np.testing.assert_allclose(estimates['diverse'].reshape(-1,3,3)[:,:,0],old['estimates']['diverse'],atol=1e-10)
    cases = []
    for ix in (slice(61,None),slice(61)):
        signals = {k:v.reshape(-1,3,3)[ix] for k,v in estimates.items()}
        cases.append([stream(y[ix],signals,a['launch'][ix],phase) for phase in (-1,0,1)])
    return dict(cases=cases,cpu=cpu+process_time()-start,
                branches=int(y[:,:,1:,:,0].size+2*y[:,:,1:,:,0].sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    s = report()
    _write(ROOT/'results.json',s)
    print(s['cpu'],s['branches'])
    for group in s['cases']:
        for c in group:
            print(c['phase'],c['passed'],c['controls'])
            print({k:v['all'] for k,v in c['stats'].items()})
