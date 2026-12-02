"""Separate ordinary left sector timing and target-distance rejections without changing decisions."""
from pathlib import Path
from contextlib import closing
from time import process_time
from unittest.mock import patch

import numpy as np
from . import tt326_far_audit as first
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

OUT=first.ROOT/'old-left-gate-projections.json'


def report():
    t=first.prior;p=t.checked(); d=_read(t.COMMISSION); all_= []; start=process_time()
    for r in d['rows']:
        if r['forced_component']!='left':continue
        c=r['card']; shots=[]; side=t.OP.old.atlas(); backup=side.screen
        def main(c,leg,fallback=True):
            return (t.menu(c,leg,fallback,force='left') if leg==1 else t.FIRST.menu(c,leg,fallback))
        with (patch.object(t.OP,'portfolio',main),t.driver.enabled(),t.centered(p['ready']),closing(t.OP.arena()) as a):
            def projected(path,sector,target=None,*,timing=True,witness_index=None):
                hit=backup(path,sector,target,timing=timing,witness_index=witness_index)
                req=a.partner.requests[-1] if a.partner.requests else {}
                if (hit is not None and sector=='left' and not timing and target is None and req.get('leg')==1 and
                    any(dict(v,target=req['target'])==v for v in req['portfolio'][:3])):
                    aim=np.array(req['target']); xyz=np.array(hit['state'][1:4]); uncapped=backup(path,sector,timing=True)
                    unclocked=backup(path,sector,aim,timing=False); both=backup(path,sector,aim,timing=True)
                    shots.append(dict(aim=aim.tolist(),geometric=hit,timed_without_target=uncapped,target_without_timing=unclocked,
                                      both=both,raw_position_error=(xyz-aim[:3]).tolist()))
                return hit
            a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
            with patch.object(side,'screen',projected):
                for u in r['actions']:a.exchange(u,np.zeros(5))
            if digest_json(a.events)!=digest_json(r['events']) or digest_json(a.point_placements())!=digest_json(r['positions']):
                raise ValueError('Observer altered an archived physical outcome')
        all_.append(dict(id=c['id'],events=digest_json(r['events']),geometry_candidates=shots))
    rows=[q for r in all_ for q in r['geometry_candidates']]
    report=dict(archived_audit=_hash(first.OLD),source=_hash(Path(__file__)),actual_original_matches=True,
      count=len(rows),timed_without_target=sum(q['timed_without_target'] is not None for q in rows),
      target_without_timing=sum(q['target_without_timing'] is not None for q in rows),
      both=sum(q['both'] is not None for q in rows),cases=all_,cpu_s=process_time()-start)
    if report['count']!=_read(first.OLD)['stage_counts']['left']['same_sector_geometry']:
        raise ValueError('Cross-section observer failed to account for each old certified candidate')
    _write(OUT,report);print('TT326 old left gate decomposition', {k:report[k] for k in ('count','timed_without_target','target_without_timing','both')},flush=True)


if __name__=='__main__':
    report()
