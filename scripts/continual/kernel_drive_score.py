"""CL1841. Carry response estimates through each branch's own earlier movements."""
from pathlib import Path
import json

import numpy as np

from . import arm_kernel_action as action
from .kernel_drive_fit import FIT,ROOT,motor,test,inputs,pins,pair,recall,cpu
from .kernel_recall_film import base,SIZE

ROLES = ('ready','association','constant','swap','pooled','reverse')


def retrieve(state,bank,role,foreign=None):
    prior,w = recall.recall(state,bank,role if role in ('swap','pooled','ready') else 'association',foreign)
    context = motor.difference(state,prior)
    if role=='constant':
        context[:] = 0.
        context[:,0] = w.sum()
    elif role=='reverse':
        context *= -1.
    return context


def changes(e,bank,foreign,weights):
    rows = []
    z = {}
    for role in ROLES:
        c = retrieve(e['state'],bank[role],role,foreign)
        z[role] = c
        w = weights[int(role=='constant')]
        rows.append(motor.values(e['landing'],motor.basis(e['frames']),c,w[None])[0])
    return np.stack(rows),z


def one(e,r,bank,foreign,weights,play,sim):
    x,contexts = changes(e,bank,foreign,weights)
    u,q = play(e['p'][0],e,x,np.repeat(e['state'][None],len(ROLES),axis=0),detail=True)
    action.record(e,u,q[:,:,:3],sim,r)
    n,h = pair.common.grade(sim,e,u)
    if e['frames']:
        cost,turn,issued,tail = pair.common.base.motion.motion(e,q[:,:,:3],u)
    else:
        cost,turn,issued,tail = np.zeros((4,len(ROLES)))
    out,lessons = {},{}
    for j,k in enumerate(ROLES):
        m = test.replay(e,u,q,j)
        lessons[k] = recall.record(e['state'],m)
        change = np.flatnonzero((u[j]!=u[0]).any(1))
        t = r['trace'][16+int(change[0])]['obs']['now'] if len(change) else None
        if not np.any(contexts[k]):
            assert not len(change)
        out[k] = dict(first=t,n=int(n[6,j]),high=int(h[6,j]),floor=int(n[:,j].min()),
                      strong=int(h[:,j].min()),turns=int(turn[j]),issued=int(issued[j]),
                      tail=float(tail[j]),cost=float(cost[j]),context=contexts[k],
                      before=[int(t is not None and len(r['contacts'])>i and t<r['contacts'][i]['time'])
                              for i in range(2)])
    return out,lessons


def retrieve_weights():
    record = json.loads(FIT.read_bytes())
    assert pins(list(map(Path,record['pins'])))==record['pins']
    return np.array([record[k]['weights'] for k in ('full','constant')])


def run(panel,files,weights,play,sim):
    count,width = SIZE[panel]
    paths = []
    cases,_ = test.records(panel,paths)
    rows = []
    banks = [{k:[] for k in ROLES} for _ in range(count)]
    for slot in range(width):
        pending = []
        for g in range(count):
            i = g*width+slot
            r = action.read(panel,i,paths)
            e = test.build(panel,i,r,cases[i])
            out,lessons = one(e,r,banks[g],banks[(g+1)%count]['ready'],weights,play,sim)
            rows.append(dict(i=i,seed=r['seed'],play=out))
            pending.append(lessons)
        for bank,item in zip(banks,pending,strict=True):
            for k in ROLES:
                bank[k].append(item[k])
    files.update(paths)
    return sorted(rows,key=lambda x:x['i'])


def summarize(rows,width):
    from unittest.mock import patch
    with patch.object(test,'ROLES',ROLES):
        report = test.summary(rows,width)
    for role in ROLES:
        report[role]['slot'] = np.array([r['play'][role]['n'] for r in rows]).reshape(-1,width).sum(0)
    return report


def main():
    w = retrieve_weights()
    files = inputs()|{FIT,Path(__file__)}
    panels = {}
    with pair.runtime() as (play,sim):
        for panel,(_,width) in SIZE.items():
            rows = run(panel,files,w,play,sim)
            stats = summarize(rows,width)
            for k,v in stats.items():
                print(panel,k,v['n'],v['floor'],v['turns'],v['issued'],v['displaced'],v['slot'])
            panels[panel] = dict(rows=rows,plays=stats)
    def total(k,t):
        return sum(p['plays'][k][t] for p in panels.values())
    run_camera = []
    for k in ('association','constant'):
        omit = max(max(p['plays'][k]['by']) for p in panels.values())
        if (total(k,'n')>total('ready','n')+max(0,omit) and not total(k,'displaced') and
                total(k,'turns')<=total('ready','turns') and
                all(p['plays'][k]['n']>=p['plays']['ready']['n'] for p in panels.values())):
            run_camera.append(k)
    print('advance',run_camera)
    base.write(ROOT/'results.json.gz',dict(panels=panels,advance=run_camera,pins=pins(files),
                                          cpu=cpu()+json.loads(FIT.read_bytes())['cpu']))


if __name__=='__main__':
    main()
