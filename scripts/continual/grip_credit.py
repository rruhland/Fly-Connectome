"""CL102. Separate a useful direction memory from the cost of committing."""
from itertools import permutations
from pathlib import Path
from time import process_time
import numpy as np
from . import grip_recall_score as fresh
from .grip_recall_score import h,prior,_read,_write,digest

ROOT = Path('artifacts/cl102_grip_credit')
ROLES = ('cold','wins','faults','reset')


def load(panel,files):
    src = (fresh.ROOT if panel else h.ROOT)/'results.json'
    files.add(src)
    ref = _read(src)
    assert all(digest(k)==v for k,v in ref['pins'].items())
    if panel:
        order = fresh.sequence()
        x = dict(zip(order,ref['features'],strict=True))
        job = fresh.job
        recorded = ref['records']
    else:
        order = prior.ORDER
        x = {k:z[0] for k,z in zip(order,ref['angles'],strict=True)}
        job = prior.job
        recorded = {r:q['history'] for r,q in ref['scenarios']['intact'].items()}
    catalog = {}
    for a,i in order:
        for k in fresh.job.ROLES:
            folder = job.folder(a,k)
            src = folder/f'fixed-{i:02}.json.gz'
            files.update([src,folder/'fixed.json'])
            assert digest(src)==_read(folder/'fixed.json')['files'][i]
            g = _read(src)
            catalog[a,i,k] = dict(returns=g['returns'],points=[dict(windows=p['windows'],credit=p['credit'])
                for p in g['points']],impulse=g['impulse'])
    for role in ROLES[:3]:
        assert fresh.history(role,order,x,[],catalog)==recorded[role]
    return order,x,catalog,job.ANGLES,panel


def retrieval(history,x,catalog,phase):
    stored = []
    queries = []
    for i,r in enumerate(history):
        a,j = r['slot'],r['round']
        key = x[a,j][0]
        if key is not None and stored:
            nearest = min(reversed(stored),key=lambda rec:abs(rec[0]-key))
            _,p,other,round_index,write = nearest
            k = prior.BY_VALUE[write['value']]
            assert k==r['policy'] and p<i
            reverse = prior.BY_VALUE[-write['value']]
            values = [catalog[a,j,mode]['returns'] for mode in (k,reverse,'reset')]
            queries.append(dict(from_index=p,to_index=i,new_grip=other!=a,new_camera=(phase*other+round_index)%4!=(phase*a+j)%4,
                won=write['legal'],observed=values[0],reversed=values[1],wait=values[2]))
        else:
            assert r['policy']=='reset'
        if r['write'] is not None:
            assert key is not None
            stored.append((key,i,a,j,r['write']))
    out = {}
    for name,won in [('win',True),('fault',False)]:
        items = [q for q in queries if q['won']==won]
        out[name] = dict(n=len(items),new_grip=sum(q['new_grip'] for q in items),
                         new_camera=sum(q['new_camera'] for q in items),
                         both=sum(q['new_grip'] and q['new_camera'] for q in items))
        for alt in ('reversed','wait'):
            gain = sum(q['observed']>0 and q[alt]==0 for q in items)
            loss = sum(q['observed']==0 and q[alt]>0 for q in items)
            out[name][alt] = dict(gain=gain,loss=loss,net=gain-loss,
                                   delta=sum(q['observed']-q[alt] for q in items))
    return dict(queries=queries,summary=out)


def contrast(a,b):
    rows = []
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        if u['policy']!=v['policy']:
            rows.append(dict(index=i,a=u['policy'],b=v['policy'],delta=u['score']-v['score'],
                             opening=int(u['opening'])-int(v['opening'])))
    return rows


def study(order,x,catalog,angles,phase):
    def play(role,keys):
        return fresh.history(role,keys,x,[],catalog)
    rec = {k:play(k,order) for k in ROLES}
    known,best = [],[]
    for a,i in order:
        fixed = 'positive' if angles[a]>0 else 'negative'
        known.append(catalog[a,i,fixed]['returns'])
        best.append(max(catalog[a,i,k]['returns'] for k in fresh.job.ROLES))
    def counts(scores):
        return dict(total=sum(scores),zeros=scores.count(0),median=float(np.median(scores)),scores=scores)
    choices = {k:counts([r['score'] for r in records]) for k,records in rec.items()}
    choices.update(known=counts(known),best=counts(best))
    orders = []
    for first in permutations(order[:4]):
        keys = list(first)+order[4:]
        cases = {}
        for name in ROLES:
            scores = [r['score'] for r in play(name,keys)]
            cases[name] = [sum(scores),scores.count(0)]
        orders.append(cases)
    values = {k:np.stack([z[k] for z in orders]) for k in ROLES}
    return dict(choices=choices,versus_cold={k:contrast(rec[k],rec['cold']) for k in ('wins','faults')},
                interventions={k:retrieval(rec[k],x,catalog,phase) for k in ('cold','faults')},
                orders=orders,mean={k:v.mean(0).tolist() for k,v in values.items()})


def run():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(j.__file__) for j in (fresh,h,prior))
    studies = {}
    for i,k in enumerate(('cl088','cl101')):
        studies[k] = study(*load(i,files))
        d = studies[k]
        print(k,d['mean'],d['choices']['known'],d['choices']['best'])
        print(d['versus_cold']['faults'])
        print({name:g['summary'] for name,g in d['interventions'].items()})
    _write(ROOT/'results.json',dict(studies=studies,cpu=process_time()-start,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run()
