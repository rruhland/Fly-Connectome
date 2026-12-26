"""CL1327. Learn a joint response under unreliable experience."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import desk_motion as src, sliding_fit as fit

ROOT = Path('artifacts/cl1327_uncertain_drop')
BANK = ROOT/'fit.json'


def draw(r,rng):
    params = r['params'].copy()
    params[109] = level = rng.uniform(.46,.64)
    prior = level if rng.random()<.55 else rng.uniform(.46,.64)
    ratio = np.clip(prior+rng.normal(0,.02),.43,.635)
    incoming = -r['effects'][0]['request']['incoming']
    h = r['h']+(ratio-r['ratio'])*60*incoming/9.81+rng.uniform(-.5,.5)
    return dict(r,params=params),dict(time=(params[107]+15+h)/30,ratio=ratio)


def main():
    start = process_time()
    data = json.loads(src.DATA.read_text())
    rng = np.random.default_rng(132700)
    default = np.array(src.run.weights())
    mean = best = default.copy()
    spread = np.full((6,3),3.)
    population = []
    history = []
    with fit.fork.runtime() as test:
        for i in range(24):
            w = mean+spread*(.8*rng.normal(size=(96,6,1))+.6*rng.normal(size=(96,6,3)))
            w[0],w[1],w[2] = best,mean,default
            examples = [draw(r,rng) for r in data['rows']]
            score,ok = map(np.array,zip(*(fit.objective(test,r,o,w) for r,o in examples)))
            y = score.mean(axis=0)
            elite = np.argsort(-y,kind='stable')[:12]
            best = w[elite[0]]
            mean = .22*mean+.78*w[elite].mean(axis=0)
            spread = np.maximum(.15,.35*spread+.65*w[elite].std(axis=0))
            history.append([float(y[elite[0]]),int(ok[:,elite[0]].sum()),int(ok[:,2].sum())])
            population.extend((best,mean))
        w = np.array([default,*population])
        check = [draw(r,rng) for _ in range(4) for r in data['rows']]
        score,ok = map(np.array,zip(*(fit.objective(test,r,o,w) for r,o in check)))
        j = int(np.argmax(score.mean(axis=0)))
    files = {src.DATA,ROOT/'PROTOCOL.md',Path(__file__),Path(fit.__file__),*map(Path,data['pins'])}
    d = dict(w=w[j].tolist(),index=j,practice=history,checks=ok.sum(axis=0).tolist(),
             training=[r['seed'] for r in data['rows']],cpu=process_time()-start,pins={
             str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    BANK.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(j,d['checks'][0],d['checks'][j],d['cpu'])


if __name__=='__main__':
    main()
