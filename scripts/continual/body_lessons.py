"""CL509. Separate sensorimotor experience from task success."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import sys
from . import scatter as job, achieved_motion as inverse, live_revision as live
from .scatter import study

ROOT = Path('artifacts/cl509_body_lessons')
ROLES = ('win','fault','mixed')
SOURCE = live.ROOT/'online/live-0.json.gz'
SLOTS = (0,1,2,4,5,6)


@lru_cache(maxsize=1)
def learn():
    data = live.prior._read(SOURCE)
    assert all(live.digest(p)==h for p,h in data['pins'].items())
    stride = study.snapshot.restore().stride
    models = {k:inverse.Policy(stride) for k in ROLES}
    ids = []
    for g in data['games']:
        assert g['complete'] and len(g['requests'])==g['returns']+1
        if g['returns']<2:
            continue
        p, = g['points']
        ids.append(p['card']['id'])
        for role,r in zip(ROLES[:2],g['requests'][-2:],strict=True):
            start = r['tick']
            assert start+24<=min(r.get('recovery',len(p['obs'])),len(p['obs']))
            m = models[role]
            m.reset()
            for j in range(start,start+24):
                _,_,q,ref = p['obs'][j]
                m.observe(q,ref,True)
                m.record(p['actions'][j])
    w,f,b = models.values()
    assert len(set(ids))==19 and w.n==f.n==len(ids)*5*23*12
    b.gram = (w.gram+f.gram)/2
    b.target = (w.target+f.target)/2
    b.n = w.n
    for m in models.values():
        m.reset()
    return models,ids


def build(role,*_):
    bus = study.snapshot.restore(slow=True)
    bus.player.model = deepcopy(learn()[0][role])
    return study.interface.Limited(bus,False).step


if __name__=='__main__':
    slot = int(sys.argv[1])
    if slot not in SLOTS:
        raise ValueError(slot)
    job.run(slot,ROOT,ROLES,build,(Path(__file__),SOURCE,Path(inverse.__file__),Path(live.__file__)))
