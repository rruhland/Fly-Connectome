"""Exact original-camera readout of the real TT369 seed and new practice branches."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt369_rejected_proposals as old, tt302_original_stereo_replay as stereo
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt375_visual_practice')
PLAN=ROOT/'sensor-protocol.json'
BASE=ROOT/'seed-camera.json.gz'
ID,LEG=6908,13
DT=1/60.


def archive():
    d=_read(old.ROOT/'results.json')
    r=next(q for q in d['rows'] if q['id']==ID and q['leg']==LEG)
    f=Path(r['tape']);z=_read(f)
    row=z['rows'][0];card=z['cards'][0]
    if not (r['actual']['touched'] and not r['actual']['paid'] and _hash(f)==r['tape_sha256'] and r['actual_input_same']):
        raise ValueError('Study begins from an actual same-incoming physical interaction, not a proposal')
    return r,f,z,card,row


def seal():
    d,f,z,c,r=archive()
    p=dict(id=ID,leg=LEG,tick=d['proposal']['tick'],pins={str(f):_hash(f) for f in
                 (f,old.PLAN,old.ROOT/'results.json',Path(__file__),Path(stereo.__file__),stereo.OPTIC)},
           sensor='Reissue exact recorded controls in the ordinary arena and render the original actual 30Hz '
                  'stereo. Re-run original causal selected observation and read signed departure with TT302 '
                  'counterfactual-free observer. No native touch time, coordinate, velocity or net classification '
                  'authorizes or teaches a movement. Exact event parity is mandatory.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Source sensor geometry or physically used controls changed')
    if not PLAN.exists():_write(PLAN,p)
    return p


def capture(card,shot,actions,events,placements,ready,queries,clock,timeout):
    row=dict(shot=shot,actions=actions,events=events,placements=placements,score=audit(events,opening_side=1),searches=queries)
    with (stereo.enabled(),stereo.fast_bounce.enabled(),old.h.old.base.native.driver.enabled(),
          stereo.stock.centered(ready),closing(old.h.OP.arena()) as a):
        cam,rig,stride,lo,hi=stereo.stock.resources(a)
        with closing(cam):r=stereo.expose(a,cam,rig,stride,lo,hi,ready,card,row)
    records=stereo.classify(r)
    # This decision window begins at the public failed search, not a native
    # contact label. The fitted phase uses the actual selected stereo only.
    local=[v for v in records if clock-21<=v['gate']<=clock+21]
    u=next((v['observer'] for v in local if v['observer']['kind']=='observed_deflection' and v['observer']['available_s']<=timeout),None)
    return dict(raw=r,local_optical_attempts=local,selected_observer=u,source_commands_sha256=digest_json(actions))


def seed():
    p=seal();b,f,k,c,r=archive();clock=p['tick']
    if BASE.exists():
        d=_read(BASE)
        if d['sensor_protocol_sha256']!=_hash(PLAN):raise ValueError('Changed physical and public source')
    else:
        d=capture(c,r['shot'],r['actions'],r['events'],r['placements'],k['ready'],[q for q in r['searches'] if q['tick']<clock],
                  clock,clock*DT+1.0)
        r0=d['raw'];x=np.asarray(r0['public_estimate'][clock][1]);expected=np.asarray(b['proposal']['camera'])
        q=np.asarray(r0['encoder_blade'][clock][1:7]);expected_q=np.asarray(b['proposal']['joints'])
        if not np.array_equal(x,expected) or not np.array_equal(q,expected_q):raise ValueError('Known current public action boundary not reproduced')
        d.update(sensor_protocol_sha256=_hash(PLAN),original_search_camera_match=True,source_archived_tape_sha256=_hash(f),
                 original_search_q_match=True)
        _write(BASE,d)
    print('TT375 actual stock-selected optical seed',d['selected_observer'],flush=True)
    return d


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','seed'));p=cli.parse_args().stage
    seal() if p=='seal' else seed()
