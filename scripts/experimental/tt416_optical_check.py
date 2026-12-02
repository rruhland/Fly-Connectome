"""Independently check the camera descriptor against 36 original physical tapes."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt402_exit_learning as old, tt416_optical_departure as optical
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash

ROOT=Path('artifacts/tt416_optical_check')


def check():
    result=[]
    for role in ('zero','plus','minus'):
        tape=old.ROOT/f'practice-{role}.json.gz'
        data=_read(tape);law=old.LAW
        with (law.coach(law.draw,Counter()),law.h.old.base.native.driver.enabled(),
              law.low.base.native.centered(data['ready']),closing(law.OP.arena()) as a):
            for card,row in zip(data['cards'],data['rows'],strict=True):
                a.launch(row['shot'],card=card);a.partner.reset(seed=card['seed'])
                path=[]
                original=a._contacts
                def capture(incoming):
                    original(incoming)
                    path.append((a.data.time*60.,a.ball.copy()))
                with patch.object(a,'_contacts',capture):
                    for u in row['actions']:
                        a.exchange(u,np.zeros(5))
                if digest_json([a.events,a.point_placements()])!=digest_json([row['events'],row['placements']]):
                    raise ValueError('Changed physical game')
                events=row['events'];raw=list(enumerate(row['tt402']['raw_stereo']))
                stereo=[(2*t,p) for t,p in raw]
                for offer in row['placements']['delivered']:
                    t0=offer['near_bounce']['time'];hit=offer['near_contact'];start=offer['far_contact']['time']
                    # Evaluation matches the first causal body approach cue in each official incoming.
                    cues=[j for j,q in enumerate(row['tt402']['ticks']) if start*60<=j<=(t0+.6)*60 and q[0]>0.]
                    if not cues:
                        result.append(dict(id=card['id'],role=role,leg=offer['leg'],status='no_public_approach_cue',paid=offer['near_landed']))
                        continue
                    view=optical.describe(stereo,cues[0])
                    after=hit['time'] if hit else float('inf')
                    end=next((e['time'] for e in events if e['time']>after+.005 and
                              (e['kind'] in ('point','net','bounce') or e['kind']=='contact' and e.get('side')==-1)),float('inf'))
                    actual=optical.crossings([(t,p) for t,p in path if after*60<=t<=end*60],max_gap=1)
                    result.append(dict(id=card['id'],role=role,leg=offer['leg'],paid=offer['near_landed'],
                                       hit=hit is not None,actual=actual,**view))
    grades={}
    for i,y in enumerate(optical.PLANES):
        measured=[r for r in result if 'actual' in r and r['crossings'][i] is not None]
        pairs=[r for r in measured if r['actual'][i] is not None]
        error=[np.array(r['crossings'][i])-r['actual'][i] for r in pairs]
        grades[str(y)]=dict(observed=len(measured),paired=len(pairs),without_pre_collision_truth=len(measured)-len(pairs),
                     physical_crossings_with_cue=sum(r.get('actual',[None,None])[i] is not None for r in result),
                     median_abs_clock_x_z=np.median(np.abs(error),axis=0).tolist() if error else None,
                     p90_abs_clock_x_z=np.quantile(np.abs(error),.9,axis=0).tolist() if error else None)
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(ROOT/'validation.json',dict(method=_hash(Path(optical.__file__)),source_games=36,offers=len(result),
                                      states=dict(Counter(r['status'] for r in result)),planes=grades,rows=result))
    print(grades,flush=True)


if __name__=='__main__':
    check()
