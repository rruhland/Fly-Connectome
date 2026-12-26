"""CL1313. Test signed velocity predictions against completed measurements."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import servo_state as trial,feedback_motion_score as earlier

ROOT = Path('artifacts/cl1313_servo_state')
SOURCES = dict(guided=('1199_frame_play','guided'),soft=('1175_soft_mount','wide'),
               turns=('1310_soft_turn','online'))
ROLES = (*trial.LABELS,'adaptive','frozen','fresh')


def run(history):
    start = process_time()
    prior = json.loads(earlier.old.tool.PRIOR.read_text())['broad']
    live,frozen,fresh = [trial.Body(prior) for _ in range(3)]
    testing = False
    reports = {k:[] for k in ROLES}
    for q,u,labels in history:
        for m in (live,frozen,fresh):
            m.reset()
        blocks = {k:{} for k in ROLES}
        for i,(a,b) in enumerate(zip(u,q,strict=True)):
            seed,after,phase = labels[i]
            p = live.tick(a,b)
            p['frozen'] = frozen.tick(a,b,not testing)['adaptive']
            if after and not testing:
                for j in range(max(0,i-8),i):
                    fresh.tick(u[j],q[j],False)
            p['fresh'] = fresh.tick(a,b,testing)['adaptive'] if after else p['adaptive']
            testing |= bool(after)
            if not after or phase!='play' or i+1==len(q) or labels[i]!=labels[i+1]:
                continue
            for k in ROLES:
                blocks[k].setdefault(seed,[]).append(dict(prediction=p[k].tolist(),change=(q[i+1]-b).tolist(),
                    at=i+1,held=bool(np.array_equal(a,u[i-1] if i else np.zeros(3)))))
        for k,v in blocks.items():
            for key,rows in v.items():
                reports[k].extend(earlier.old.turns.events(key,rows))
    return reports,live.probabilities().tolist(),process_time()-start


def main():
    start = process_time()
    ref = earlier.ROOT/'results.json'
    prior = json.loads(ref.read_text())
    files = {Path(__file__),Path(trial.__file__),Path(earlier.__file__),ref,ROOT/'PROTOCOL.md',*map(Path,prior['pins'])}
    real = []
    for key,tape in earlier.old.tool.logs.read(StringIO(earlier.old.tool.logs.recorded())):
        q,u = (np.array([t[k] for t in tape]) for k in (2,1))
        real.append((q,u,[(key,int(key)>=51,'play')]*len(tape)))
    panels = dict(desk=[real])
    for name,(source,role) in SOURCES.items():
        panel = panels[name] = []
        for g in range(4):
            f = ROOT.parent/f'cl{source}/part-{g}.json.gz'
            files.add(f)
            with gzip.open(f) as stream:
                rows = [r for r in json.load(stream) if r['role']==role]
            q,u,_,names,_,_ = earlier.span.data(rows)
            panel.append([(q,u,[(rows[j]['seed'],j>=4,b) for j,b in names])])
    results = {}
    cpu = 0.
    with ProcessPoolExecutor(4) as pool:
        for name,histories in panels.items():
            runs = list(pool.map(run,histories))
            cpu += sum(s[2] for s in runs)
            scores = {}
            for k in ROLES:
                v = sum((s[0][k] for s in runs),[])
                s = scores[k] = earlier.old.turns.summary(v)
                s['tail'] = float(np.percentile([abs(e['change']-e['prediction']) for e in v],95))
                s['per_offer'] = {j:earlier.old.turns.summary([e for e in v if e['id']==j])['all']
                                  for j in sorted({e['id'] for e in v})}
                if name!='desk':
                    del s['events']
                if name in prior['scores'] and k in ('memory','feedback','response'):
                    other = dict(memory='neighbors',feedback='all',response='linear')[k]
                    assert abs(s['all']['mae']-prior['scores'][name][other]['all']['mae'])<1.e-10
                print(name,k,*[round(s[x]['mae'],5) for x in ('all','held','early')],round(s['tail'],5),
                      *[s[x][y] for x in ('all','held') for y in ('correct','reversals','false')],flush=True)
            results[name] = dict(scores=scores,weights=[s[1] for s in runs])
    data = dict(results=results,cpu=cpu+process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
