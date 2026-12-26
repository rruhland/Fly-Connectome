"""CL1423. Replay release evidence with the complete delivered wrist history."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from . import identity_gap, release_identity, descent_shape_score as shape, descent_replay
from . import wrist_queue_images as render
from .wrist_queue_images import ROOT,scene,slow


def replay(marks,events,full):
    locks = release_identity.Locks()
    cursor = 0
    side = None
    last = -float('inf')
    for j,d in enumerate(marks):
        gate,wrist = d['gate'],d['wrist']
        t,now = gate['stamp'],gate['read']
        if now<last:
            raise ValueError('Read clock went backwards')
        last = now
        start = cursor
        while cursor<len(events) and events[cursor]['stamp']+.001<=now:
            if cursor and events[cursor]['stamp']<=events[cursor-1]['stamp']:
                raise ValueError('Nonmonotonic wrist clock')
            cursor += 1
        if wrist!=(events[cursor-1] if cursor else None):
            raise ValueError('Inconsistent paired frame')
        lock = locks.observe(now,t,d['ball'],d['face'],wrist)
        if lock:
            side = identity_gap.Departure(t,lock[:3])
            hand = identity_gap.Departure(wrist['stamp'],wrist['ball'])
            a = release_identity.Fall(t,lock[:3])
            b = release_identity.Fall(wrist['stamp'],wrist['ball'])
        elif side:
            side.update(t,d['ball'])
            a.observe(t,d['ball'])
            selected = events[start:cursor] if full else ([wrist] if wrist else [])
            for w in selected:
                hand.update(w['stamp'],w['ball'])
                b.observe(w['stamp'],w['ball'])
        if not full:
            expected = [dict(began=q.began,broken=q.broken) for q in (side,hand)] if side else None
            assert gate['continuity']==expected
        if gate['allowed']:
            assert gate['evidence'] and gate['clearance']>.1 and side
            continuity = all(not q.broken and q.began is not None for q in (side,hand))
            continuity = continuity and abs(side.began-hand.began)<=.060
            raw = marks[:j]+[dict(d,gate=dict(gate,verified=True))]
            accept = continuity and a.violation is None and b.violation is None and shape.assess(raw)['veto']
            if not full and continuity:
                assert accept==descent_replay.permit(raw)
            return dict(read=now,at=now if accept else None,continuity=continuity,
                        side=side.began,wrist=hand.began,broken=hand.broken,
                        envelope=(a.violation is None and b.violation is None))
    return dict(read=None,at=None)


def evaluate(seed,kind,frames,events,deadline):
    old = replay(frames,events,False)
    new = replay(frames,events,True)
    assert old['read']==new['read']
    return dict(seed=seed,kind=kind,latest=old,queue=new,deadline=deadline)


def summarize(rows):
    return {k:dict(timely=sum(r['kind'] in scene.POS and 0<=r[k]['at']<r['deadline'] for r in rows if r[k]['at'] is not None),
                   positive=sum(r['kind'] in scene.POS and r[k]['at'] is not None for r in rows),
                   false=[[r['seed'],r['kind']] for r in rows if r['kind'] in scene.NEG and r[k]['at'] is not None])
            for k in ('latest','queue')}


def main():
    t = process_time()
    src = slow.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins']),
             *(Path(m.__file__) for m in (render,scene,scene.render,scene.study,shape,identity_gap,release_identity))}
    actual,challenge = [],[]
    for g in range(4):
        rows = slow.archive.read(slow.ROOT/'vision/local'/f'part-{g}.json.gz')
        logs = slow.archive.read(slow.ROOT/f'wrist-{g}.json.gz')
        for r,h in zip(rows,logs,strict=True):
            assert r['seed']==h['seed']
            kind = 'drop' if r['level'] else 'carry'
            deadline = r['contacts'][0]['time'] if r['contacts'] else 0.
            q = evaluate(r['seed'],kind,r['detections'],h['events'],deadline)
            assert q['latest']['at']==next((d['gate']['read'] for d in r['detections'] if d['gate']['verified']),None)
            actual.append(q)
    for g in range(8):
        p = ROOT/f'part-{g}.json.gz'
        files.add(p)
        records = slow.archive.read(p)
        for r in records:
            challenge.append(evaluate(r['seed'],r['kind'],r['frames'],r['events'],r['deadline']))
        for k in ('latest','queue'):
            assert challenge[-1][k]==challenge[-len(records)][k]
    stats = dict(play=summarize(actual),challenge=summarize(challenge))
    d = dict(stats=stats,play=actual,challenge=challenge,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,[(r['seed'],r['kind'],r['queue']['at']) for r in actual+challenge
                 if r['latest']['at']!=r['queue']['at']],d['cpu'])


if __name__=='__main__':
    main()
