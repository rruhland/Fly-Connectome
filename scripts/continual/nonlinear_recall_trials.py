"""CL1717. Prequential replay including the first Desk movement and each return."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import nonlinear_recall as model, recorded_reentry as old
from .nonlinear_recall import ROOT,Bank,run,servo
from .interleaved_pitch_score import read,digest

REFERENCE = old.ROOT/'results.json.gz'
HASH = 'a5db92f624cee28fc618231fa1a6a1846d463c10655549eff841aa4d2d2b89c2'
OUT = ROOT/'trials.json.gz'
NAMES = ('route','pooled','own','own_route','fresh')


def replay(files):
    assert digest(REFERENCE)==HASH and digest(ROOT/'PROTOCOL.md')==model.LOCK
    past = read(REFERENCE)
    assert all(digest(k)==v for k,v in past['pins'].items())
    files.extend(map(Path,past['pins']))
    text = old.logs.recorded()
    assert sha256(text.encode()).hexdigest()==past['git'][old.logs.SOURCE]
    prior = json.loads(old.arm_profile.PRIOR.read_bytes())['broad']
    pooled = servo.Body(prior)
    full = Bank(prior)
    own = {k:(servo.Body(prior),Bank(prior)) for k in ('table','bounce','desk')}
    # Preserve exact recorded values. Reintegrating writes can break distance ties.
    measured = {k:np.array([v[1] for v in tape[:-1]]) for k,tape in old.logs.read(StringIO(text))}
    rows = []
    for item,prev in zip(old.streams(files,text),past['records'],strict=True):
        g,kind,i,key,du,q = item
        assert (g,kind,i)==(prev['group'],prev['kind'],prev['index'])
        assert json.loads(json.dumps(key))==prev['key']
        writes = measured[key] if kind=='desk' else np.cumsum(du,axis=0)
        if kind=='desk':
            assert not np.any(q[0])
            np.testing.assert_array_equal(np.diff(writes,axis=0,prepend=np.zeros((1,3))),du)
        variants = [full,pooled,*own[kind],servo.Body(prior)]
        scores = {}
        if kind=='desk' and i==0:
            full.mask = True
            scores['masked'] = run(full,du,q,writes)
            full.mask = False
        for name,actor in zip(NAMES,variants,strict=True):
            scores[name] = run(actor,du,q,writes)
        route = scores['route']
        assert route['keys']==prev['keys'] and route['selected']==prev['selected']
        np.testing.assert_allclose(route['weights'],prev['final'],atol=1e-8,rtol=0)
        for role,baseline in [('route','full'),('own_route','own'),('masked','masked')]:
            if role in scores:
                np.testing.assert_allclose(scores[role]['linear'],prev['errors'][baseline],
                                           atol=1e-8,rtol=0)
        if kind=='desk':
            np.testing.assert_allclose(scores['own']['err'],prev['errors']['nonlinear'],
                                       atol=1e-8,rtol=0)
        rows.append(dict(kind=kind,index=i,key=key,group=g,scores=scores))
        if kind=='desk' and not i:
            print(g,key,len(rows),process_time(),flush=True)
    assert len(rows)==270
    return rows,past['git']


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',REFERENCE,Path(model.__file__)]
    rows,git = replay(files)
    output = dict(rows=rows,git=git,pins=old.simulation.src.pins(files),cpu=process_time())
    with OUT.open('xb') as f:
        f.write(gzip.compress(json.dumps(output,allow_nan=False,separators=(',',':')).encode(),
                              mtime=0,compresslevel=4))
    print(len(rows),process_time())


if __name__=='__main__':
    main()
