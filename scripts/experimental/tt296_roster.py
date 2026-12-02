"""Reserve the fresh TT296 exam before any live coreset run or TT297 draw."""
from pathlib import Path
import re

import numpy as np

from . import tt294_earned_retention as previous
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt296_online_retention')
ALLOCATION=ROOT/'allocation.json'
N,SEED=8,296021226


def seal():
    if ALLOCATION.exists():
        return _read(ALLOCATION)
    baseline=previous.tt287.checked()
    past={}; mark=re.compile(r'^tt(\d+)(?:_|$)')
    for d in sorted(Path('artifacts').iterdir()):
        m=mark.match(d.name)
        if not d.is_dir() or not m or int(m[1])>=296:
            continue
        for p in sorted(d.rglob('*.json')):
            if 'protocol' in p.stem or p.name in ('design.json','plan.json','next-reserve.json') or p.stem.endswith('-plan'):
                past[str(p)]=_hash(p)
    launches=measured_launches(previous.tt287.FEEDS)
    deny=set(baseline['excluded_ids']); seeds=set()
    for p in past:
        for r in previous.tt287.fresh.records(_read(Path(p))):
            i=r.get('id',r.get('release'))
            if i in launches:
                deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))

    def fp(i):
        return digest_json([v for k,v in sorted(launches[i].items()) if k!='id'])

    known={fp(i) for i in deny if i in launches}
    low,high=np.asarray(baseline['measurement_bounds']); pool=[]
    for i,d in sorted(launches.items()):
        axis=np.asarray([d[k] for k in previous.tt287.fresh.KEYS]); f=fp(i)
        if i not in deny and f not in known and np.all((axis>low)&(axis<high)):
            pool.append(i); known.add(f)
    r=np.random.default_rng(SEED)

    def new_seed():
        while (v:=int(r.integers(1,2**30))) in seeds:
            continue
        seeds.add(v)
        return v

    accepted=[dict(card(int(i),'full',j,new_seed()),profile='reach',opening='random',reply_seed=new_seed())
              for j,i in enumerate(r.choice(pool,N,replace=False))]
    # Actual live course reuses the already reserved first eight TT291
    # practice cards. There is no new practice-launch reservation here.
    document=dict(schema='tt296-no-preview-shared-held-8-v1',assessment=accepted,
                  allocated_measurement_sha256={str(c['id']):fp(c['id']) for c in accepted},
                  measurement_bounds=baseline['measurement_bounds'],eligible_pool=len(pool),seed=SEED,
                  past_at_assignment=past,excluded_recorded_release_ids=sorted(deny),
                  scope='Select opening measurements and seeds without physical trial or model outcome. Reuse all '
                        'eight assigned held cards under raw TT273; no inspection of new arms determined this choice.')
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(ALLOCATION,document)
    print('TT296 reserve', [r['id'] for r in accepted], len(pool),flush=True)
    return document


if __name__=='__main__':
    seal()
