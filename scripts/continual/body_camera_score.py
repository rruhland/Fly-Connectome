"""CL1269. Compare visual retrieval on matching forecasts and exact recorded readings."""
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from . import sensor_recall_score as previous,body_camera as model,varied_response
from .sensor_recall_score import old,arm,source

ROOT = Path('artifacts/cl1269_body_camera')


def history(marks,tape):
    for m in marks:
        available = tuple((t,u if t<m.read-1.e-8 else None,q) for t,u,q in tape[:6] if t<=m.read+1.e-8)
        yield previous.model.Mark(m.frame,m.read,m.gap,m.dx,None,available)


def main():
    start = process_time()
    p = previous.ROOT/'results.json'
    prior = varied_response.ROOT/'results.json'
    d = json.loads((source.ROOT/'results.json').read_text())
    fit = json.loads(prior.read_text())
    body = arm.logs.recorded()
    assert sha256(body.encode()).hexdigest()==fit['digest']
    raw = subprocess.check_output(['git','show',d['source']])
    assert sha256(raw).hexdigest()==d['sha256']
    tapes = dict(arm.logs.read(StringIO(body)))
    desk = [(k,list(history(ms,tapes[k]))) for k,ms in model.vision.read(StringIO(raw.decode('utf-8-sig')))]
    weights = np.array(json.loads(model.vision.WEIGHTS.read_text())['weights'])
    def initial():
        players = dict(single=model.vision.Learner(weights))
        for k,f in fit['results'].items():
            players[k] = model.Learner(weights,f)
            players[k+'_coarse'] = model.Learner(weights,f,coarse=True)
            players[k+'_later'] = model.Learner(weights,f,revisit=True)
        return players
    def compare(activations,reference,players):
        rows = old.compare(activations,reference,players)
        for r in rows:
            for k in players:
                if k!='single':
                    assert k in r['mass']
        return rows
    players = initial()
    records = d['records']
    physical = compare(desk,records['desk'],players)
    mid = initial()
    compare(desk[:4],records['desk'][:4],mid)
    back,second = [],[]
    for g in range(4):
        path = source.PANEL/f'part-{g}.json.gz'
        inputs = {key:list(zip(np.arange(6)*1000/30,u,q,strict=True))
                  for key,u,q in varied_response.old.history(path,'balanced')}
        sim = [(key,list(history(ms,inputs.get(key,[])))) for key,ms in source.simulation(path,'balanced')]
        ref = records['sim'][8*g:8*g+8]
        back.extend(dict(r,room=g) for r in compare(sim,ref,deepcopy(players)))
        temp = deepcopy(mid)
        compare(sim,ref,temp)
        second.extend(dict(r,room=g) for r in compare(desk[4:],records['desk'][4:],temp))
    stats = dict(desk=old.score([r for r in physical if r['i']]),
                 first=old.score([r for r in back if not r['i']]),later=old.score([r for r in back if r['i']]),
                 second=old.score(second),each=[old.score([r for r in second if r['room']==g]) for g in range(4)])
    files = {p,prior,Path(__file__),Path(model.__file__),ROOT/'PROTOCOL.md',*map(Path,fit['pins'])}
    result = dict(stats=stats,desk=physical,back=back,second=second,
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
