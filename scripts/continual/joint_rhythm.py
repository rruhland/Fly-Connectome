"""CL1113. Outcome-directed, derivative-free rehearsal of joint rate sequences."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import resource
import subprocess
from time import process_time
import numpy as np

from . import drift_reach as desk
from .drift_reach import base,digest

ROOT = Path('artifacts/cl1113_joint_rhythm')
SCRIPT = Path(__file__).with_suffix('.cjs')
ROLES = ('shared','individual')
N = 64


def merit(hits):
    def margin(i):
        if len(hits)<=i:
            return 0.
        speed,rise,radius,_ = hits[i]
        return max(0.,min(1.15,rise/.045,speed/.05))+.08*max(0.,1.-radius/.076)
    second,pair,_,third = base.events(hits)
    return second+2*pair+third+.55*margin(1)+margin(2)+.2*margin(3)


def change(patterns):
    return np.square(np.diff(patterns.astype(float),axis=1,prepend=0.)/8).mean((1,2))


def mutations(parents,rng,scale,shared):
    # Shared timing perturbations plus per-joint deviations. Each axis
    # has the same marginal noise scale in either condition.
    pick = rng.integers(len(parents),size=N)
    timing = np.arange(30)
    z = rng.standard_normal((N,11,4))
    a = np.exp(-.5*np.square((timing[:,None]-np.arange(11)*3)/1.5))
    a /= np.linalg.norm(a,axis=1,keepdims=True)
    innovations = a@z
    common = innovations[:,:,:1]
    noise = common if shared else .8*common+.6*innovations[:,:,1:]
    return np.clip(np.rint(parents[pick]+scale*noise),-8,8).astype(int)


def practice(run,g,shared):
    rng = np.random.default_rng(1113000+g)
    stock = np.array(base.patterns()[0])
    x = np.repeat(stock[rng.choice(len(stock),N,replace=False),:,None],3,axis=2)
    scores,patterns,experience = [],[],[]
    for cycle in range(8):
        if cycle:
            best = np.argsort(-np.array(scores),kind='stable')[:12]
            x = mutations(np.array(patterns)[best],rng,6.-.55*cycle,shared)
        data = run(x.tolist())
        rewards = np.array([[merit(h) for h in sample] for sample in data])
        scores.extend(rewards.mean(1)-.035*change(x))
        patterns.extend(x.tolist())
        experience.extend(data)
    return patterns,experience,int(np.argmax(scores))


def probe(g):
    start = process_time()
    with desk.setup(g):
        records,worlds,packet = base.prefix(g)
        live = [r for r in records if 'at' in r]
        split = sum('at' in r for r in records[:4])
        assert 0<split<len(live)
        with subprocess.Popen(['node',SCRIPT],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            def ask(patterns,rows,verify=False):
                msg = dict(patterns=patterns,rows=rows,sign=packet['sign'],alternate=packet['alternate'])
                if verify:
                    msg.update(commands=packet['commands'])
                proc.stdin.write(json.dumps(msg)+'\n')
                proc.stdin.flush()
                return json.loads(proc.stdout.readline())
            def train(x):
                return ask(x,packet['rows'][:split])
            result = {}
            for role in ROLES:
                patterns,earlier,chosen = practice(train,g,role=='shared')
                later = ask(patterns,packet['rows'][split:])
                valid = []
                for j,(r,w,raw) in enumerate(zip(live,worlds,packet['rows'],strict=True)):
                    hits = [x[j] for x in earlier] if j<split else [x[j-split] for x in later]
                    credit = np.array([base.events(h) for h in hits])
                    ids = {chosen}
                    for col in credit.T:
                        if col.any():
                            ids.add(int(col.argmax()))
                    for i in sorted(ids):
                        valid.append((i,j,dict(raw,index=i),hits[i]))
                    r[role] = dict(selected=hits[chosen],possible=credit.any(0).tolist(),
                                   counts=credit.sum(0).tolist())
                verified = []
                for (i,j,_,hits),tape in zip(valid,ask(patterns,[v[2] for v in valid],True),strict=True):
                    b = base.space.fork(worlds[j])
                    for k,steps in enumerate(tape):
                        b.advance(live[j]['at']+k,steps)
                        if b.end or len(b.hits)>=5:
                            break
                    actual = base.values(b.hits)[:4]
                    np.testing.assert_allclose(actual,hits[:4],atol=1.e-8,rtol=0.)
                    verified.append(dict(i=i,seed=live[j]['seed'],hits=actual))
                result[role] = dict(chosen=chosen,patterns=patterns,verified=verified,practice=earlier)
            proc.stdin.close()
            assert proc.wait()==0
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(rows=records,training=result,cpu=process_time()-start+usage.ru_utime+usage.ru_stime)


def main():
    import gzip
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',desk.ROOT/'results.json',Path(desk.__file__)}
    files.update(map(Path,json.loads((desk.ROOT/'results.json').read_text())['pins']))
    with ProcessPoolExecutor(4) as pool:
        for g,d in enumerate(pool.map(probe,range(4))):
            d['pins'] = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
            (ROOT/f'case-{g}.json.gz').write_bytes(gzip.compress(json.dumps(d,allow_nan=False).encode(),mtime=0))
            print(g,d['cpu'],flush=True)


if __name__=='__main__':
    main()
