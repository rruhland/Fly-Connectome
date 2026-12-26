"""CL1365. Matched gradient-free practice under uncertain shoulder response."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import drop_practice as parent, supported_motor as previous

ROOT = Path('artifacts/cl1365_travel_practice')
MODEL = ROOT/'fit.json'
MODES = ('normal','limited','mixed')


def internal(tape,origin,amount=1.,direction=0):
    """Simulator only. Filter absolute shoulder requests after the behavior cut."""
    if not amount:
        return tape
    out = tape.astype(float,copy=True)
    low = -16. if direction<=0 else -np.inf
    high = 16. if direction>=0 else np.inf
    for j in range(tape.shape[1]):
        z = out[:,j-3,1] if j>=3 else origin
        out[:,j,1] = np.minimum(z+high,np.maximum(z+low,tape[:,j,1]))
    if amount!=1.:
        out[:,:,1] = tape[:,:,1]+amount*(out[:,:,1]-tape[:,:,1])
    return out


def train(mode):
    evaluate = parent.evaluate
    def score(test,w,examples):
        idx = 0
        def vary(p,u):
            nonlocal idx
            strength = dict(normal=0.,limited=1.,mixed=float(idx%2))[mode]
            idx += 1
            return test(p,internal(u,p[111],strength))
        return evaluate(vary,w,examples)
    with patch.object(parent,'evaluate',score):
        return parent.train('pair')


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',previous.MODEL,parent.MODEL,
             *(Path(p) for f in (previous.MODEL,parent.MODEL) for p in json.loads(f.read_text())['pins'])}
    with ProcessPoolExecutor(3) as pool:
        models = dict(zip(MODES,pool.map(train,MODES),strict=True))
    base = json.loads(parent.MODEL.read_text())
    assert models['normal']['w']==base['motor']['one']
    models['smooth'] = json.loads(previous.MODEL.read_text())['fit']
    files.add(previous.SOURCE)
    d = dict(models=models,training=base['training'],cpu=process_time()-start+sum(models[k]['cpu'] for k in MODES),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(d,allow_nan=False)+'\n')
    print({k:(v['initial'],v['wins']) for k,v in models.items()},d['cpu'])


if __name__=='__main__':
    main()
