"""CL1361. Learn a motor in the three-update region covered by public recordings."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import command_overlap as study, drop_practice as parent

ROOT = Path('artifacts/cl1361_supported_motor')
MODEL = ROOT/'fit.json'
SOURCE = study.ROOT/'results.json'


def bounds():
    return np.array(json.loads(SOURCE.read_text())['support']['all']['online']['bounds'])


def project(d,last,past,region):
    """Constrain net displacement and leave room to reduce an eight-count step."""
    lo,hi = region
    lower = np.maximum(-8,lo-last-past)
    upper = np.minimum(8,hi-last-past)
    # At the next update a change of 8 still requires at least 1 in its direction.
    lower = np.where(last-9<lo,np.maximum(lower,-7),lower)
    upper = np.where(last+9>hi,np.minimum(upper,7),upper)
    return np.clip(d,lower,upper)


def actions(region):
    def act(r,w,prior,timing,update):
        p = np.asarray(r['params'])
        o = p[111:114]
        a = np.asarray(r['response'])
        if a.ndim==2:
            a = a[:,:3].sum(axis=1)
        lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
        tape = r['commands'][0]
        out = np.broadcast_to(tape,(len(w),len(tape),5)).copy()
        u = np.zeros((len(w),3))
        v,past = u.copy(),u.copy()
        for j in range(r.get('lock',0),r['length']):
            if update and j==update[0]:
                _,timing,prior = update
            h = timing-j
            if h< -10:
                break
            d = parent.prior.change(w,h,prior,r['incoming'],a,o,u,v)
            y = np.clip(u+project(d,v,past,region),lo,hi)
            out[:,j,1:4] = y+o
            past,v,u = v,y-u,y
        out[:,j+int(h>=-10):,1:4] = (u+o)[:,None]
        return out
    return act


def main():
    start = process_time()
    region = bounds()
    baseline = json.loads(parent.MODEL.read_text())
    selected = max(baseline['trials'],key=lambda t:t['score'])
    with patch.object(parent.prior,'act',actions(region)):
        fit = parent.train(selected['key'])
    files = {Path(__file__),ROOT/'PROTOCOL.md',parent.MODEL,SOURCE,*map(Path,baseline['pins'])}
    d = dict(bounds=region.tolist(),training=baseline['training'],fit=fit,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(selected['key'],selected['wins'],fit['initial'],fit['wins'],d['cpu'])


if __name__=='__main__':
    main()
