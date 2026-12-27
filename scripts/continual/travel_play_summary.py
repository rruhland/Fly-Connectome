"""CL1784. Compare online choice with actions, schedule and wrong credit."""
from pathlib import Path

import numpy as np

from . import travel_play_memory as memory, travel_play_score as verify
from .travel_play_score import study, MODES, pair, ROOT, src, check, common

ROLES = ('prior','active','online','switch','wrong')


def history(batch,wrong):
    m = memory.Memory(wrong)
    log = []
    for row in batch:
        j = m.choose()
        value = m.observe(row[MODES[j]]['arcs'])
        log.append(dict(action=j,value=value,after=m.value.copy(),count=m.count.copy()))
    return log


def totals(rows):
    data = check.report(rows,ROLES)
    base = np.array([r['prior']['hits'] for r in rows])
    for k,s in data.items():
        n = np.array([r[k]['hits'] for r in rows])
        rise = np.array([r[k]['heights'] for r in rows])
        v = n-base
        s.update(floor=int(sum(r[k]['floor'] for r in rows)),strong=int(sum(r[k]['strong'] for r in rows)),
                 gained=int(v.clip(min=0).sum()),lost=int((-v).clip(min=0).sum()),
                 displaced=int(((n==0)&(base>0)).sum()),rise=int(rise.sum()),
                 height_pairs=int((rise>=2).sum()),heights=rise.tolist(),
                 powers=n.tolist(),delta=v.reshape(-1,4).sum(1).tolist(),
                 attempt=n.reshape(-1,4).sum(0).tolist())
    return data


def main():
    paths = [ROOT/f'check-{j}.json.gz' for j in range(0,28,4)]
    data = [pair.read(p) for p in paths]
    rows = [r for d in data for r in d['rows']]
    assert [r['seed'] for r in rows]==list(range(study.FIRST,study.FIRST+28))
    assert all(r['level'] for r in rows[:24]) and all(r['level'] is None for r in rows[24:])
    rows = rows[:24]
    logs = []
    for i in range(0,24,4):
        batch = rows[i:i+4]
        info = {k:history(batch,k=='wrong') for k in ('online','wrong')}
        for j,r in enumerate(batch):
            for k,x in info.items():
                r[k] = r[MODES[x[j]['action']]]
            r['switch'] = r[MODES[int(j>0)]]
            assert all(r[k]['film']['params'][31:58]==batch[0]['prior']['film']['params'][31:58]
                       for k in MODES)
        logs.append(info)
    stats = {}
    for group,batch in [('all',rows),('weak',[r for r in rows if r['level']<.7]),
                        ('lively',[r for r in rows if r['level']>.7])]:
        stats[group]=dict(n=len(batch),actors=totals(batch))
    files = [*paths,Path(__file__),Path(memory.__file__),Path(verify.__file__),Path(check.__file__)]
    output = dict(stats=stats,logs=logs,simulation_cpu=sum(d['cpu'] for d in data))
    common.write(ROOT,output,files)


if __name__=='__main__':
    main()
