"""Action-only replay of the original controls and one actual mixed practice point in native physics."""
from contextlib import ExitStack, closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt326_supported_left_course as t
from .tt19_view_full_game import digest_json
from .tt29_arm_clearance import ArmClearance
from .tt29_rally_physics import mujoco
from .tt4_transfer_trial import _hash, _read, _write

ROOT=t.ROOT
OUT=ROOT/'native-controls.json.gz'


def replay(doc,r,c,menu,clearance=False):
    start=process_time()
    with ExitStack() as es:
        es.enter_context(patch.object(t.OP,'portfolio',menu))
        es.enter_context(t.old.driver.enabled())
        es.enter_context(t.old.centered(doc['ready']))
        a=es.enter_context(closing(t.OP.arena()))
        a.launch(r['shot'],card=c); a.partner.reset(seed=c['seed'])
        if clearance:
            cad=es.enter_context(closing(t.OP.arena(detail='cad')))
            a.sample_clearance(True)
            a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
        rec=t.old.Trace(a)
        es.enter_context(patch.object(a,'_contacts',rec.capture))
        for u in r['actions']:
            a.exchange(u,np.zeros(5))
        pos=a.point_placements()
        if digest_json([pos,a.events,t.audit(a.events,opening_side=1)])!=digest_json([r['placements'],r['events'],r['score']]):
            raise ValueError(f'Exact unchanged underlying shot or native award differed at {c["id"]}')
        return dict(id=c['id'],score=r['score'],events_sha256=digest_json(a.events),placements_sha256=digest_json(pos),
                    trace=rec.result(pos,a.events),clearance=a.clearance_result() if clearance else None,
                    replay_cpu_s=process_time()-start,controls=len(r['actions']),actual_simulated_s=float(a.data.time))


def verify():
    t.checked();old=t.old.checked()
    selected=dict(mixture_cad=(ROOT/'live.json.gz',t.composite,(9287,)),
                  standard=(t.old.BASE,t.old.FIRST.menu,None),
                  ordinary_whole=(Path(old['baselines']['ordinary']['whole']),t.old.ORDINARY,None))
    d=dict(schema='tt326-exact-action-only-native-v1',replay_source=_hash(Path(__file__)),roles={})
    if OUT.exists():
        prior=_read(OUT)
        if prior['complete']:return
        if (prior['replay_source']!=d['replay_source'] or
                any(v['sha256']!=_hash(selected[r][0]) for r,v in prior['roles'].items())):
            raise ValueError('Completed action reissue prefix has different provenance')
        d=prior
    for role,(path,menu,subset) in selected.items():
        source=_read(path); cases=d['roles'].setdefault(role,dict(path=str(path),sha256=_hash(path),games=[]))['games']
        done={q['id'] for q in cases}
        for r,c in zip(source['rows'],source['cards'],strict=True):
            if c['id'] in done or (subset is not None and c['id'] not in subset):continue
            q=replay(source,r,c,menu,clearance=role=='mixture_cad')
            if role=='mixture_cad' and digest_json(q['trace'])!=digest_json(r['tt278']):
                raise ValueError('Audited physical certification differs from complete learned rally')
            cases.append(q)
            _write(OUT,dict(**d,complete=False) if 'complete' not in d else d)
            print('TT326 exact control',role,c['id'],q['score'],flush=True)
    d['complete']=True
    _write(OUT,d)


if __name__=='__main__':
    verify()
