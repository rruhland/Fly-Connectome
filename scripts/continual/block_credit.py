"""CL629. Learn joint corrections backward under a fixed feedback continuation."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import feedback_forks as fork, paired_rosters as test
from .feedback_forks import cuts, worker, digest, engine

ROOT = Path('artifacts/cl629_block_credit')
ROLES = ('rolling','trained','reverse','mean','shuffle')
WIDTH = 4
SCALE = np.array([.1,.08,.05,.65,.75,1.,1.])


def proposal(base, alternative):
    room = np.maximum(0.,.8-np.abs(base))
    return np.clip(alternative-base,-room,room)


def label(legal):
    center, plus, minus = legal
    return 0 if center else int(plus)-int(minus)


class Memory:
    def __init__(self, rows, depth):
        self.x = np.array([v['x'] for v in rows])
        self.y = np.array([np.array(v['probe'])*label(v['legal']) for v in rows])
        self.shuffled = np.random.default_rng(629+depth).permutation(self.y)
        self.mean = self.y.mean(axis=0)

    def read(self, x, role):
        if role=='mean':
            return self.mean
        y = self.shuffled if role=='shuffle' else self.y
        dist = np.sum((self.x-x)**2,axis=1)
        idx = np.argsort(dist,kind='stable')[:4]
        w = (1.+np.any(y[idx]!=0.,axis=(1,2)))/(.05+dist[idx])
        return (-1 if role=='reverse' else 1)*np.average(y[idx],axis=0,weights=w)


class Actor:
    def __init__(self,key,tape,banks,role,probe=None):
        self.tape,self.banks,self.role = tape,banks,role
        self.key = key/SCALE
        self.end = round(key[2]*60)
        assert 16<=self.end<=len(tape)
        self.probe = probe
        self.inputs = {}

    def __call__(self,tick,q,ref):
        base = self.tape[tick]
        depth = (self.end-1-tick)//WIDTH
        if depth<0 or depth>=len(self.banks)+(self.probe is not None):
            return base
        k = (tick-self.end)%WIDTH
        if not k:
            self.inputs[depth] = x = np.r_[self.key,(q-ref)/.06]
            self.delta = (self.probe if depth==len(self.banks)
                          else self.banks[depth].read(x,self.role))
        return np.clip(base+self.delta[k],-.8,.8)


def archive(slot,files):
    path = fork.ROOT/f'case-{slot}.json.gz'
    files.add(path)
    d = worker._read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d['rows']


def examples(slot,files,hand,long,train,practice):
    source = cuts if practice else test
    saved = archive(slot,files) if practice else None
    for i,(s,p,tick,j,r,_) in enumerate(source.cases(slot,files)):
        assert not s['received'] and not s['latch']
        args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
        cut = long.P.cache._Cut(s['state'],False,args)
        key = np.r_[r['choice']['f'],r['choice']['key']]
        tape = cuts.command(train,p,tick,r)
        info = dict(slot=slot,id=p['card']['id'],leg=j,key=key.tolist())
        alt = None
        if practice:
            row = saved[i]
            assert all(row[k]==info[k] for k in ('id','leg','key'))
            assert row['steps'][4]>=round(r['clock']) and fork.ROLES[4]=='inverse'
            alt = np.array(row['u'][4])
        yield cut,key,tape,info,alt,p
    if practice:
        assert len(saved)==i+1


def practice_stage(env,examples,banks):
    rows = []
    depth = len(banks)
    for cut,key,tape,info,alt,p in examples:
        stop = round(key[2]*60)-WIDTH*depth
        segment = slice(stop-WIDTH,stop)
        delta = proposal(tape[segment],alt[segment])
        players = [Actor(key,tape,banks,'trained',k*delta) for k in (0,1,-1)]
        out,u,q,steps = fork.evaluate(*env,cut,players)
        assert min(steps)>=stop
        x = players[0].inputs[depth]
        for i in (1,2):
            np.testing.assert_array_equal(x,players[i].inputs[depth])
            np.testing.assert_array_equal(q[0,:segment.start+1],q[i,:segment.start+1])
        if depth==0:
            side = engine.half_table.outcome(out['legal'],out['landing'])
            engine.check(p,info['leg'],dict(side=int(side[0]),hit=bool(out['approach'][0,18]==1)))
        rows.append(dict(**info,x=x.tolist(),probe=delta.tolist(),legal=out['legal'].astype(bool).tolist(),
                         steps=steps,u=u.tolist(),q=q.tolist()))
    print('depth',depth,len(rows),np.sum([r['legal'] for r in rows],axis=0),
          sum(abs(label(r['legal'])) for r in rows),'saves',flush=True)
    return rows


def assess(t,env,cases,banks):
    rows = []
    for cut,key,tape,info,_,p in cases:
        def actors():
            return [Actor(key,tape,[] if role=='rolling' else banks,role) for role in ROLES]
        players = actors()
        out,u,q,steps = fork.evaluate(*env,cut,players)
        side = engine.half_table.outcome(out['legal'],out['landing'])
        engine.check(p,info['leg'],dict(side=int(side[0]),hit=bool(out['approach'][0,18]==1)))
        awards = np.zeros((len(players),3),bool)
        awards[:,0] = out['legal']
        idx = np.flatnonzero(awards[:,0])
        if len(idx):
            for k,dz in enumerate((-.001,.001),1):
                changed = t.A.shifted(env[2],cut,dz)
                others = actors()
                proof,*_ = fork.evaluate(*env,changed,[others[i] for i in idx])
                awards[idx,k] = proof['legal']
        rows.append(dict(**info,awards=awards.tolist(),steps=steps,side=side.tolist(),
                         u=u.tolist(),q=q.tolist()))
        print(info['slot'],len(rows),side,flush=True)
    return rows


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[max(slot,0)]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (test,cuts,cuts.recorder,worker,cuts.revise,cuts.live,
        fork,engine,engine.access,engine.access.stand,engine.motor,engine.motor.cam,engine.motor.path,
        engine.native,engine.native.advance,engine.native.advance.a,engine.half_table,
        body,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    train = worker.training(files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    env = long,sim,arena
    path = ROOT/'train.json.gz'
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            if slot<0:
                cases = [v for i in range(4) for v in examples(i,files,hand,long,train,True)]
                assert len(cases)==93
                stages,banks = [],[]
                for depth in range(3):
                    stage = practice_stage(env,cases,banks)
                    stages.append(stage)
                    banks.append(Memory(stage,depth))
                data = dict(stages=stages)
            else:
                files.add(path)
                d = worker._read(path)
                assert all(digest(k)==v for k,v in d['pins'].items())
                banks = [Memory(rows,i) for i,rows in enumerate(d['stages'])]
                assert any(b.y.any() for b in banks)
                held = {r['id'] for r in d['stages'][0]}
                cases = list(examples(slot,files,hand,long,train,False))
                assert not any(v[3]['id'] in held for v in cases)
                data = dict(rows=assess(t,env,cases,banks))
                path = ROOT/f'case-{slot}.json.gz'
    finally:
        arena.close()
        stock.close()
    worker._write(path,dict(**data,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
