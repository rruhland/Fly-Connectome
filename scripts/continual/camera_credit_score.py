"""CL1258. Compare prediction-weighted credit across the CL1257 transitions."""
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from . import camera_context_score as check,camera_credit as credit
from .camera_context_score import source,model

ROOT = Path('artifacts/cl1258_camera_credit')


def main():
    start = process_time()
    parent = check.ROOT/'results.json'
    prev = json.loads(parent.read_text())
    d = json.loads((source.ROOT/'results.json').read_text())
    raw = subprocess.check_output(['git','show',d['source']])
    assert sha256(raw).hexdigest()==d['sha256']
    desk = list(model.read(StringIO(raw.decode('utf-8-sig'))))
    weights = np.array(json.loads(model.WEIGHTS.read_text())['weights'])
    examples = []
    for g in range(4):
        h = source.simulation(source.SOURCE/f'part-{g}.json.gz','online')
        for r in model.replay(h,model.Learner(weights)):
            examples.extend(r['rows'])
    scale = model.summary(examples)['frozen']
    def initial():
        return dict(all=credit.Credit(weights,scale,False),weighted=credit.Credit(weights,scale))
    players = initial()
    records = d['records']
    physical = check.compare(desk,records['desk'],players)
    mid = initial()
    check.compare(desk[:4],records['desk'][:4],mid)
    back,second = [],[]
    for g in range(4):
        sim = list(source.simulation(source.PANEL/f'part-{g}.json.gz','balanced'))
        ref = records['sim'][8*g:8*g+8]
        back.extend(dict(r,room=g) for r in check.compare(sim,ref,deepcopy(players)))
        temp = deepcopy(mid)
        check.compare(sim,ref,temp)
        second.extend(dict(r,room=g) for r in check.compare(desk[4:],records['desk'][4:],temp))
    for key,rows in [('desk',physical),('back',back),('second',second)]:
        for a,b in zip(rows,prev[key],strict=True):
            assert all(a[k]==b[k] for k in ('id','frame','target','at'))
            for k in ('single','motion'):
                a['pred'][k] = b['pred'][k]
    stats = dict(desk=check.score([r for r in physical if r['i']]),
                 first=check.score([r for r in back if not r['i']]),later=check.score([r for r in back if r['i']]),
                 second=check.score(second),each=[check.score([r for r in second if r['room']==g]) for g in range(4)])
    files = {parent,Path(__file__),Path(credit.__file__),ROOT/'PROTOCOL.md',*map(Path,prev['pins'])}
    result = dict(stats=stats,desk=physical,back=back,second=second,scale=scale,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k in ('desk','first','later','second'):
        print(k,stats[k]['n'],{n:[round(x,3) for x in a] for n,a in stats[k]['mae'].items()},stats[k]['mass'])
    print(scale,result['cpu'])


if __name__=='__main__':
    main()
