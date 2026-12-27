"""CL1800. Identify which of the retained appearance associations changed decisions."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import camera_reuse as study

ROOT = Path('artifacts/cl1800_appearance_credit')
ROLES = ('retrieve','no_area','no_curve','restart','no_initial','past_blocks',
         'recent','shift','no_family','reset')


def choose(x,bank,role,i):
    pool = bank
    if role=='restart':
        pool = bank[8*(i//8):]
    if role=='no_initial' and i>=16:
        pool = bank[8:]
    if role=='past_blocks':
        pool = bank[:8*(i//8)]
    if role=='no_family':
        pool = [v for v in bank if (v['i']//4)%4!=(i//4)%4]
    if role=='shift' and bank:
        pool = [dict(v,key=bank[(k+len(bank)//2)%len(bank)]['key']) for k,v in enumerate(bank)]
    if role=='recent':
        return pool[-4:]
    return sorted(pool,key=lambda y:np.linalg.norm((np.array(y['key'])-x['key'])/study.SCALE))[:4]


def stream(batch,condition,role):
    bank = []
    rows = []
    for i,d in enumerate(batch):
        name = study.scene.SCENES[(condition+int(8<=i<16))%3]
        for j,r in enumerate(d['records']):
            images = r['cameras'][name]
            x = images['genuine']['context']
            pool = choose(x,bank,role,i)
            mode = role if role in ('reset','no_area','no_curve') else 'carry'
            out = study.measure(x,pool,mode)
            yes = out['center'] is not None
            valid = bool(yes and r['truth'] and np.linalg.norm(
                np.subtract(out['center'],r['truth']))<=.5*x['key'][3])
            hits = [k for k,v in images.items() if k!='genuine' and study.measure(
                v['context'],pool,mode)['center'] is not None]
            rows.append(dict(seed=d['seed'],start=condition,scene=name,frame=j,i=i,accepted=yes,
                correct=valid,eligible=not r['removed'] and images['genuine']['raw'] is None,hits=hits,
                negative=[k for k in hits if images[k]['raw'] is None and not r['removed']],
                donors=[v['i'] for v in pool],**out))
        bank.append(dict(i=i,key=x['key'],**x['post']))
    return rows


def evaluate(batch):
    roles = {k:[r for c in range(3) for r in stream(batch,c,k)] for k in ROLES}
    for role in ('reset','retrieve'):
        source = [r for c in range(3) for r in study.run(batch,role,c,True)]
        assert [dict(r,donors=None) for r in roles[role]]==[dict(r,donors=None) for r in source]
    gains = [i for i,(a,b) in enumerate(zip(roles['retrieve'],roles['reset'],strict=True))
             if a['eligible'] and a['correct'] and not b['correct']]
    assert len(gains)==6
    summary = {}
    for k,rows in roles.items():
        drops = [r for r in rows if r['i']<24]
        kept = [rows[i]['correct'] for i in gains]
        summary[k] = dict(all=study.count(drops),retained=kept,
            held=study.count([r for r in rows if r['i']>=24]),
            final=study.count([r for r in drops if r['i']>=16]),
            changed=[r for j,r in enumerate(rows) if (r['eligible'] and
                r['correct']!=roles['reset'][j]['correct']) or r['negative']!=roles['reset'][j]['negative']])
    wins = [roles['retrieve'][i] for i in gains if roles['retrieve'][i]['i']>=16 and
            not roles['restart'][i]['correct']]
    ok = len(wins)>=2 and len({r['i']//4 for r in wins})>=2
    return dict(roles=summary,changes=[roles['retrieve'][j] for j in gains],wins=wins,restored=ok)


def main():
    start = process_time()
    batch,files = [],[ROOT/'PROTOCOL.md',Path(__file__),Path(study.__file__),study.ROOT/'results.json']
    prior = json.loads(files[-1].read_bytes())
    for i in range(28):
        p = study.ROOT/f'trial-{i}.json'
        assert prior['pins'][str(p)]==study.scene.digest(p)
        files.append(p)
        batch.append(json.loads(p.read_bytes()))
    result = evaluate(batch)
    for k,v in result['roles'].items():
        print(k,v['all']['correct'],v['all']['negative'],v['final']['correct'],
              ''.join(str(int(x)) for x in v['retained']))
    result.update(cpu=process_time()-start,pins=study.scene.pins(files))
    with (ROOT/'results.json').open('x') as f:
        f.write(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
