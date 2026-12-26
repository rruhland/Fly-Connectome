"""CL1270. Compare visual retrieval on matching forecasts and exact recorded readings."""
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from . import sensor_recall_score as previous,visual_write as model,varied_response,body_camera_score as prev
from .sensor_recall_score import old,arm,source

ROOT = Path('artifacts/cl1270_visual_write')


history = prev.history


def calibrate(weights):
    records = []
    for g in range(4):
        data = source.simulation(source.SOURCE/f'part-{g}.json.gz','online')
        records.extend(model.body.vision.replay(data,model.body.vision.Learner(weights)))
    groups = [np.array([model.errors(r) for r in rec['rows']]) for rec in records if rec['rows']]
    scale = np.mean(np.concatenate(groups),axis=0)
    scores = [float(np.mean(e/scale)) for e in groups]
    return scale.tolist(),float(np.percentile(scores,95)),scores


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
    desk = [(k,list(history(ms,tapes[k]))) for k,ms in model.body.vision.read(StringIO(raw.decode('utf-8-sig')))]
    weights = np.array(json.loads(model.body.vision.WEIGHTS.read_text())['weights'])
    scale,threshold,training = calibrate(weights)
    def initial():
        return dict(single=model.body.vision.Learner(weights),
                    **{k:model.Memory(weights,fit['results']['narrow'],scale,threshold,k)
                       for k in ('motion','visual','union','write')})
    decisions = []
    def compare(activations,reference,players):
        rows = old.compare(activations,reference,players)
        for r in rows:
            for k in players:
                if k!='single':
                    assert k in r['mass']
        probe = deepcopy(players)
        commits = {}
        for key,v in probe.items():
            if key!='single':
                v.start()
                assert sum(m.n for m in v.fits)==sum(r['count'] for r in v.commits)
                commits[key] = v.commits
        decisions.append(commits)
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
    files = {prev.ROOT/'results.json',Path(prev.__file__),Path(model.body.__file__),p,prior,Path(__file__),Path(model.__file__),ROOT/'PROTOCOL.md',*map(Path,fit['pins'])}
    result = dict(decisions=decisions,scale=scale,threshold=threshold,training=training,stats=stats,desk=physical,back=back,second=second,
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
