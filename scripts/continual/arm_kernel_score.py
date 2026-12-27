"""CL1839. Paired chronological tests of earlier response memory."""
import json
from pathlib import Path

import numpy as np

from . import arm_kernel as kernel, arm_kernel_action as action, desk_evidence
from .arm_kernel_action import SIZE,ROOT,STEP,base,pair,old,src

ROLES = ('ready','frozen','pooled','recent','other','swap','selected')


def preparation(r):
    u,q = old.audit.parts.main.ready(r)
    return kernel.Movement(u[1:],q,u[0])


def move(r):
    rows = r['trace']
    k = next((i for i,t in enumerate(rows) if t.get('choice')),None)
    if k is None:
        return
    assert k>0
    j = next((j for j in range(k,len(rows)) if not rows[j].get('choice')),len(rows)-1)
    u = np.array([t['issued'][1:4] for t in rows[k-1:j]])/STEP
    q = np.array([t['encoder'] for t in rows[k:j+1]])/STEP
    return kernel.Movement(u[1:],q,u[0])


def controls(state,bank,foreign,prep):
    w = kernel.select(prep,bank)
    z = kernel.select(prep,foreign)
    def pooled(last):
        idx = [j for j,a in enumerate(bank) if a is not None]
        avg = np.zeros(len(bank))
        if idx:
            use = idx[-1:] if last else idx
            avg[use] = 1./len(use)
        return kernel.combine(state,bank,avg)
    own = kernel.combine(state,bank,w)
    return dict(ready=state,selected=own,frozen=own,pooled=pooled(False),recent=pooled(True),
                other=kernel.combine(state,foreign,z),swap=kernel.combine(state,foreign,w)),w


def mae(rows,key,at=None,h=1):
    scores = []
    for r in rows:
        if r['errors']:
            keep = [a[h] for j,a in enumerate(r['errors'][key]) if a[h] is not None and (at is None or j==at)]
            if keep:
                scores.append(np.mean(keep))
    return float(np.mean(scores)) if scores else None


def summarize(rows,width):
    slots = {'all':range(width),'new':[0],'changed':[width//2],'restored':[width-1],
             'repeat':[1,2,4] if width==6 else [1],
             'familiar':[1,2,4,5] if width==6 else [1,3]}
    result = {}
    for name,keys in slots.items():
        keep = [r for r in rows if r['i']%width in keys and r['errors']]
        stats = {k:dict(mae=mae(keep,k),by_step=[mae(keep,k,t) for t in range(5)],
                         horizons=[mae(keep,k,h=h) for h in range(3)]) for k in ROLES}
        result[name] = dict(n=len(keep),roles=stats)
    keep = [r for r in rows if r['i']%width in slots['familiar'] and r['errors']]
    benefit = [mae(block,'ready')-mae(block,'selected')
               for g in sorted({r['i']//width for r in keep})
               if (block:=[r for r in keep if r['i']//width==g])]
    a = result['familiar']['roles']
    result['benefit'] = benefit
    result['passed'] = (sum(benefit)>max(benefit) and a['selected']['mae']<.9*a['ready']['mae']
                        and all(a['selected']['mae']<a[k]['mae'] for k in ('other','pooled','swap','recent')))
    return result


def simulated(panel,files):
    groups,width = SIZE[panel]
    rows = []
    banks = [[] for _ in range(groups)]
    # Lock prior banks for this slot before scoring any of the groups.
    for j in range(width):
        lessons = []
        for g in range(groups):
            i = width*g+j
            r = action.read(panel,i,files)
            state = old.audit.initial(r)['table']
            prep,m = preparation(r),move(r)
            states,w = controls(state,banks[g],banks[(g+1)%groups],prep)
            errors = {k:kernel.errors(m,v,k!='frozen') for k,v in states.items()} if m is not None else {}
            rows.append(dict(seed=r['seed'],i=i,errors=errors,weights=w,
                             response={k:v[:24].reshape(3,8)[:,:3].sum(1) for k,v in states.items()}))
            lessons.append(kernel.lesson(m,state))
        for bank,lesson in zip(banks,lessons,strict=True):
            bank.append(lesson)
    rows.sort(key=lambda x:x['i'])
    return dict(rows=rows,stats=summarize(rows,width))


def desk(inputs):
    # No Ready evidence or arbitrary ordering of setups. Use all earlier movements equally.
    out = []
    bank = []
    prior = pair.run.start(1)[0]
    for i in range(41,59):
        block = [q for q in inputs['readings'] if int(q['id'])==i]
        def col(k):
            return np.asarray([[float(q[f'{k}_{j}_deg']) for j in ('shoulder','elbow','wrist')]
                               for q in block])/STEP
        u,q = col('cmd'),col('enc')
        m = kernel.Movement(u[:-1],q,np.zeros(3))
        n = len(bank)
        pooled = kernel.combine(prior,bank,np.ones(n)/max(1,n))
        recent = kernel.combine(prior,bank,[0.]*(n-1)+[1.]) if n else prior
        errors = {k:kernel.errors(m,v) for k,v in [('table',prior),('pooled',pooled),('recent',recent)]}
        out.append(dict(id=i,errors=errors,n=len(u)))
        bank.append(kernel.lesson(m,prior))
    return dict(rows=out,stats={k:{name:mae(rows,k) for name,rows in
                      [('first',out[:1]),('later',out[1:10]),('r8',out[10:])]} for k in errors})


def main():
    proof = ROOT/'action.json.gz'
    gates = pair.read(proof)['stats']
    assert all(a['before'][1]*4>=a['active'] for a in gates.values())
    files = [*action.inputs(),Path(__file__),Path(kernel.__file__),proof,Path(desk_evidence.__file__)]
    panels = {p:simulated(p,files) for p in SIZE}
    records,pins = desk_evidence.sources()
    physical = desk(records)
    out = dict(panels=panels,desk=physical,pins=src.pins(files)|pins,
               cpu=pair.cpu()+pair.read(proof)['cpu'])
    base.write(ROOT/'results.json.gz',out)
    print('cpu',out['cpu'],'desk',physical['stats'])
    for k,v in panels.items():
        s = v['stats']
        print(k,s['passed'],s['benefit'])
        for part in ('new','repeat','changed','restored','familiar'):
            a = s[part]
            print(part,a['n'],[round(a['roles'][r]['mae'],3) for r in ROLES])


if __name__=='__main__':
    main()
