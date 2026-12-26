"""CL1421. Verify image clocks, unused detections and matched movements."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import sparse_camera as run, as_placed_score as panel, release_stage as stages
from .sparse_camera import ROOT,MODE,archive
from . import desk_visibility_score as pilot
from .as_placed_score import fixed


# The tenth frame can be post-release at 48 ms. Use the last strictly
# pre-release image for both historical diagnostics. No changes to control.
def diagnostic(row):
    frames = row['visibility']
    previous = None
    repeats = 0
    last = None
    for d,f in zip(row['detections'],frames,strict=True):
        gate = d['gate']
        assert f['stamp']==gate['stamp']<=f['read']==gate['read']
        if previous:
            assert f['stamp']>previous['stamp'] and f['read']>=previous['read']
        if f['wrist'] is not None:
            assert f['wrist']<=f['read']
            if previous and f['wrist']==previous['wrist']:
                repeats += 1
        if f['renewed']:
            last = f
        if gate['evidence']:
            break
        previous = f
    clock = pilot.onset.Clock(row['wrist_ms']-row['delay_ms'])
    record = pilot.onset.inspect(row,clock)
    snapshot = next(f for f in reversed(frames) if f['read']<0)
    assert snapshot['read']<0
    record.update(warning=snapshot['valid']!=[True,True],at=snapshot['read'],repeats=repeats,
                  lock=last,valid=last['valid'] if last else [],contacts=len(row['contacts']))
    return record


def evidence(marks):
    locks = stages.release_identity.Locks()
    side = hand = None
    stage = 'lock'
    early = next(f['gate'] for f in reversed(marks) if f['gate']['read']<0)
    assert early['read']<0
    for j,d in enumerate(marks):
        gate,wrist = d['gate'],d['wrist']
        t = gate['stamp']
        pos = locks.observe(gate['read'],t,d['ball'],d['face'],wrist)
        if pos:
            side = stages.identity_gap.Departure(t,pos[:3])
            hand = stages.identity_gap.Departure(wrist['stamp'],wrist['ball'])
        if side:
            side.update(t,d['ball'])
            if wrist:
                hand.update(wrist['stamp'],wrist['ball'])
            assert gate['continuity']==[dict(began=a.began,broken=a.broken) for a in (side,hand)]
            if stage=='lock':
                stage = 'departure'
        else:
            assert gate['continuity'] is None
        if gate['evidence']:
            stage = 'clearance'
        if gate['allowed']:
            assert gate['evidence'] and gate['clearance']>.1
            stage = 'continuity'
            if all(not a.broken and a.began is not None for a in (side,hand)) and abs(side.began-hand.began)<=.060:
                raw = marks[:j]+[dict(d,gate=dict(gate,verified=True))]
                stage = 'granted' if stages.descent_replay.permit(raw) else 'veto'
            assert gate['verified']==(stage=='granted')
            break
    assert (stage=='granted')==any(d['gate']['verified'] for d in marks)
    return dict(stage=stage,early_lock=early['continuity'] is not None,read=early['read'])


def audit():
    with patch.object(pilot,'diagnostic',diagnostic),run.capture([],True),patch.object(run,'learner',run.base.learner,create=True),\
         patch.object(run,'source',run.base.source,create=True),patch.multiple(panel,run=run,ROOT=ROOT):
        panel.audit(MODE)


def timing(r,events,slow_side,slow_hand):
    frames = r['detections']
    seed = r['seed']
    times = []
    for k,(stamps,slow) in enumerate((([d['gate']['stamp'] for d in frames],slow_side),
                                      ([d['stamp'] for d in events],slow_hand))):
        rng = np.random.default_rng(seed+21+k)
        t = -.475+rng.uniform(0.,.032)
        for stamp in stamps:
            assert t==stamp
            t += .048 if slow or rng.random()<.088 else .032
        times.append(t)
    assert times[1]+.001>frames[-1]['gate']['read']
    unused = []
    gaps = []
    j = 0
    previous = None
    for d in frames:
        g = d['gate']
        stop = j
        while j<len(events) and events[j]['stamp']+.001<=g['read']:
            j += 1
        if j>stop+1:
            unused.extend(events[stop:j-1])
        w = d['wrist']
        assert w==(events[j-1] if j else None)
        if w and w['ball']:
            if previous is not None and w['stamp']-previous>.085:
                mid = [x for x in unused if x['ball'] and previous<x['stamp']<w['stamp']]
                gaps.append(dict(at=g['read'],ms=1000*(w['stamp']-previous),usable=len(mid)))
            previous = w['stamp']
        if g['allowed']:
            break
    with patch.object(stages,'evidence',evidence):
        result = stages.evaluate(r)
    return dict(**result,gaps=gaps,unused=len(unused),valid=sum(bool(x['ball']) for x in unused))


def main():
    t = process_time()
    src = run.base.ROOT/'results.json'
    files = {Path(run.__file__),Path(__file__),ROOT/'PROTOCOL.md',src,Path(stages.__file__),
             Path(run.clocks.__file__),*map(Path,json.loads(src.read_text())['pins'])}
    a,x,c = fixed.load(ROOT/MODE,files)
    b,y,_ = fixed.load(run.base.ROOT/MODE,files)
    diagnostics = []
    for g in range(4):
        p = ROOT/f'wrist-{g}.json.gz'
        files.add(p)
        rows = archive.read(ROOT/MODE/'local'/f'part-{g}.json.gz')
        for r,log in zip(rows,archive.read(p),strict=True):
            i = r['seed']
            assert i==log['seed']
            if not r['offer']:
                assert all(r[k]==y[i][k] for k in ('x','cue','warm','idle','prefix'))
            diagnostics.append(timing(r,log['events'],True,g%2==1))
    comp = fixed.contrast(a,b,x,y)
    d = dict(slow=a,usual=b,contrast=comp,diagnostics=diagnostics,cpu=c+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(a['room'],b['room'],a['missed'],comp['gain'],comp['loss'],d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit()
    else:
        main()
