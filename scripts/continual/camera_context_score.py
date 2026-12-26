"""CL1257. Match the exact same held-out reads after changing memory."""
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

import numpy as np
from . import camera_context as context,camera_future_score as source
from .camera_future_score import model

ROOT = Path('artifacts/cl1257_camera_context')


def cues(weights):
    for g in range(4):
        for _,marks in source.simulation(source.SOURCE/f'part-{g}.json.gz','online'):
            tracker = model.Learner(weights)
            for m in marks:
                pred,_ = tracker.observe(m)
                if pred:
                    yield context.describe(tracker.trio).tolist()
                    break


def compare(history,reference,players):
    copies = {k:list(model.replay(history,p)) for k,p in players.items()}
    rows = []
    for i,r in enumerate(reference):
        for v in copies.values():
            assert v[i]['id']==r['id'] and len(v[i]['rows'])==len(r['rows'])
        for j,t in enumerate(r['rows']):
            pred = dict(uninterrupted=t['pred']['online'],reset=t['pred']['reset'],frozen=t['pred']['frozen'])
            mass = {}
            for k,v in copies.items():
                a = v[i]['rows'][j]
                assert all(a[f]==t[f] for f in ('frame','at','target','received'))
                pred[k] = a['pred']['online']
                if 'mass' in a:
                    mass[k] = a['mass']
            rows.append(dict(id=r['id'],i=i,at=t['at'],frame=t['frame'],target=t['target'],pred=pred,mass=mass))
    return rows


def score(rows):
    mae = {k:[mean(abs(r['pred'][k][j]-r['target'][j]) for r in rows) for j in range(2)]
           for k in rows[0]['pred']}
    return dict(n=len(rows),mae=mae,mass={k:mean(r['mass'][k] for r in rows) for k in rows[0]['mass']})


def main():
    start = process_time()
    parent = source.ROOT/'results.json'
    d = json.loads(parent.read_text())
    raw = subprocess.check_output(['git','show',d['source']])
    assert sha256(raw).hexdigest()==d['sha256']
    desk = list(model.read(StringIO(raw.decode('utf-8-sig'))))
    weights = np.array(json.loads(model.WEIGHTS.read_text())['weights'])
    donors = list(cues(weights))
    (ROOT/'contexts.json').write_text(json.dumps(donors,allow_nan=False)+'\n')
    def initial():
        return dict(single=model.Learner(weights),context=context.Context(weights,donors),
                    motion=context.Context(weights,donors,clock=False))
    players = initial()
    records = d['records']
    physical = compare(desk,records['desk'],players)
    assert all(r['pred']['single']==r['pred']['uninterrupted'] for r in physical)
    mid = initial()
    compare(desk[:4],records['desk'][:4],mid)
    back,second = [],[]
    for g in range(4):
        sim = list(source.simulation(source.PANEL/f'part-{g}.json.gz','balanced'))
        ref = records['sim'][8*g:8*g+8]
        back.extend(dict(r,room=g) for r in compare(sim,ref,deepcopy(players)))
        temp = deepcopy(mid)
        compare(sim,ref,temp)
        second.extend(dict(r,room=g) for r in compare(desk[4:],records['desk'][4:],temp))
    stats = dict(desk=score([r for r in physical if r['i']]),
                 first=score([r for r in back if not r['i']]),later=score([r for r in back if r['i']]),
                 second=score(second),each=[score([r for r in second if r['room']==g]) for g in range(4)])
    files = {parent,Path(__file__),Path(context.__file__),ROOT/'contexts.json',ROOT/'PROTOCOL.md',
             *map(Path,d['pins'])}
    result = dict(stats=stats,desk=physical,back=back,second=second,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k in ('desk','first','later','second'):
        print(k,stats[k]['n'],{n:[round(x,3) for x in a] for n,a in stats[k]['mae'].items()},stats[k]['mass'])
    print(len(donors),result['cpu'])


if __name__=='__main__':
    main()
