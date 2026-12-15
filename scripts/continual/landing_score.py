"""CL146. Paired online choices on disjoint native first arrivals."""
from pathlib import Path
from time import process_time
import numpy as np
from . import camera_choices_score as source,landing_adaptation as model
from .camera_choices_score import _read,_write,digest
from .landing_adaptation import ROLES,Aim

ROOT = Path('artifacts/cl146_landing_adaptation')
DOSES = source.grid.ACTIONS[:5,0].tolist()
COLUMNS = ('dose','legal','target','stable','visible','bias')


def play(d,ids,plan,role,shift,sign):
    player = Aim(role)
    packet = int(role!='first')
    if role not in ('cold','simple','zero','turn'):
        for i,r in zip(ids[:16],plan,strict=True):
            player.fit(d['forecast'][i],r,d['signal'][i,DOSES.index(r),packet])
    trace = []
    for t,i in enumerate(ids[16:]):
        if role=='reset' and t%4==0:
            player.bias = 0.
        x = d['forecast'][i]
        goal = sign*(-1)**(t//4)
        r = player.choose(x,goal)
        before = player.bias
        # Only this line of the evaluator applies the unannounced offset.
        a = DOSES.index(r+shift*(1,-1,0)[t//8])
        paid = d['outcome'][i,0,a]
        y = d['signal'][i,a,packet]
        player.feedback(x,r,y,paid)
        target = paid and (d['landing'][i,a,0]>=0.)==(goal>0)
        trace.append([r,paid,target,d['outcome'][i,:,a].all(),np.isfinite(y),before])
    return np.array(trace)


def stats(t):
    # schedule, shift direction, first goal, controller, time, measurement
    z = t[...,1:5].astype(bool)
    ref = z[:,:,:,ROLES.index('frozen'):ROLES.index('frozen')+1]
    def pool(x):
        return x.sum(-2).mean((0,1,2))
    delta = [pool(z),pool(z&~ref),pool(~z&ref)]
    result = {}
    for i,role in enumerate(ROLES):
        result[role] = dict(zip(COLUMNS[1:5],delta[0][i].tolist()))
        result[role].update(gain=delta[1][i,:2].tolist(),loss=delta[2][i,:2].tolist())
    return result


def summarize(trace):
    blocks = {}
    for name,start,end in [('shifted',0,16),('a',0,8),('b',8,16),('return',16,24),
                           ('first',0,1),('early',0,5),('early_b',8,13)]:
        blocks[name] = stats(trace[:,:2,:,:,start:end])
    blocks['neutral'] = stats(trace[:,2:])
    def diff(k,item='target',role='frozen'):
        return blocks[k]['carry'][item]-blocks[k][role][item]
    gates = dict(shift=diff('shifted')>=1 and min(diff('a'),diff('b'))>0 and diff('shifted','legal')>=-1,
                 retain=min(diff(k,m) for k in ('return','neutral') for m in ('legal','target'))>=-1,
                 accelerate=min(diff('early',role=r) for r in ('cold','simple'))>0,
                 wins=diff('shifted',role='faults')>0,faults=diff('shifted',role='wins')>0)
    return dict(blocks=blocks,gates=gates)


def evaluate(d):
    plans = []
    streams = []
    traces = []
    rng = np.random.default_rng(1461215)
    for s in range(12):
        plans.append(rng.permutation([0]*6+[-1,1]*5).tolist())
    for k in (0,1):
        ids = np.flatnonzero(d['index'][:,3]//2==k)
        assert len(ids)==40
        trace = np.array([[[[play(d,ids,p,r,shift,sign) for r in ROLES] for sign in (1,-1)]
                          for shift in (1,-1,0)] for p in plans])
        traces.append(trace)
        streams.append(dict(launch=d['launch'][ids].tolist(),**summarize(trace)))
    assert len({i for s in streams for i in s['launch']})==80
    return dict(streams=streams,plans=plans,roles=list(ROLES),columns=list(COLUMNS),
                passed={k:all(s['gates'][k] for s in streams) for k in streams[0]['gates']}),np.stack(traces)


def main():
    d,proof = source.load()
    src = source.ROOT/'results.json'
    assert proof==_read(src)
    start = process_time()
    out,trace = evaluate(d)
    path = ROOT/'choices.npz'
    np.savez_compressed(path,trace=trace)
    files = [Path(__file__),Path(model.__file__),src,path,ROOT/'PROTOCOL.md']
    out.update(cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    _write(ROOT/'results.json',out)
    print(out['passed'],out['cpu'])
    for s in out['streams']:
        print(s['gates'])
        for r in ROLES:
            print(r,*[tuple(round(s['blocks'][k][r][v],2) for v in ('legal','target'))
                        for k in ('a','b','shifted','early','return','neutral')])


if __name__=='__main__':
    main()
