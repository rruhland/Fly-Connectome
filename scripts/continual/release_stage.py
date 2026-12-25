"""CL1014. Reconstruct the last completed step of release verification from marks."""
from collections import Counter
import json
from pathlib import Path
from time import process_time

from . import camera_carry as first, variable_setup as fresh, descent_replay, identity_gap, release_identity
from .camera_carry_score import load,score,sim

ROOT = Path('artifacts/cl1014_release_stage')


def evidence(marks):
    locks = release_identity.Locks()
    side = hand = None
    stage = 'lock'
    early = marks[9]['gate']
    assert early['read']<0
    for j,d in enumerate(marks):
        gate,wrist = d['gate'],d['wrist']
        t = gate['stamp']
        pos = locks.observe(gate['read'],t,d['ball'],d['face'],wrist)
        if pos:
            side = identity_gap.Departure(t,pos[:3])
            hand = identity_gap.Departure(wrist['stamp'],wrist['ball'])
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
                stage = 'granted' if descent_replay.permit(raw) else 'veto'
            assert gate['verified']==(stage=='granted')
            break
    assert (stage=='granted')==any(d['gate']['verified'] for d in marks)
    return dict(stage=stage,early_lock=early['continuity'] is not None,read=early['read'])


def evaluate(r):
    result = evidence(r['detections'])
    granted = any(t['obs']['allowed'] for t in r['trace'])
    if not granted and result['stage']=='granted':
        result['stage'] = 'downstream'
    assert granted==(result['stage']=='granted')
    return dict(seed=r['seed'],held=r['level'] is None,**result)


def summarize(rows):
    released = [r for r in rows if not r['held']]
    misses = [r for r in released if r['stage']!='granted']
    stages = Counter(r['stage'] for r in misses)
    return dict(n=len(released),misses=len(misses),stages=dict(stages),
                priority=[k for k,v in stages.items() if 2*v>=len(misses)],
                caught=sum(not r['early_lock'] for r in misses),
                false=sum(not r['early_lock'] and r['stage']=='granted' for r in released),
                held=[r['seed'] for r in rows if r['held'] and r['stage']=='granted'])


def main():
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),*[Path(m.__file__) for m in
             (first,fresh,descent_replay,identity_gap,release_identity,descent_replay.shape)]}
    data = {}
    for panel in (first,fresh):
        old = load(panel.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
        data[panel.ROOT.name] = [evaluate(r) for g in range(4) for r in sim.play.read(panel.path(g))
                                 if r['role']=='nearest']
    panels = {k:summarize(v) for k,v in data.items()}
    result = dict(panels=panels,data=data,cpu=process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(panels,result['cpu'])


if __name__=='__main__':
    main()
