"""CL1616. Active CL1514 generation with a read-only observer on delivered pixels."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from . import ready_gate as gate, setup_lesson_play as study

ROOT = Path('artifacts/cl1616_ready_gate')


def observe_images(base, modules, sessions):
    class Observed(base):
        def __init__(self, *args):
            super().__init__(*args)
            self.observers = (gate.Shadow(modules), gate.Shadow(modules,fixed=True))
            sessions.append([d.timeline for d in self.observers])
            self.arm = []
            wrist = self.streams[1]
            capture = wrist.image

            def image(stamp,sample):
                pixels = capture(stamp,sample)
                self.arm.append((stamp,pixels))
                return pixels
            wrist.image = image

        def read(self, now, sample, overlay=None):
            batch = list(super().read(now,sample,overlay))
            for detector in self.observers:
                detector.observe(now,[(r['stamp'],r['image']) for r,_ in batch],self.arm)
            self.arm.clear()
            yield from batch
    return Observed


def analyze(row, timeline):
    trace = row['trace']
    start = next((t['i']/30 for t in trace if t['started']),None)
    kept = [r for r in timeline if start is None or r['read']<=start]
    assert kept and [r['read'] for r in kept]==[t['i']/30 for t in trace[:len(kept)]]
    def first(k):
        return next((r['read'] for r in kept if r.get(k) is not None and r[k] is not False),None)
    cue = first('release')
    if start is None:
        outcome = 'unmatched' if cue is not None else 'neither'
    elif cue is None:
        outcome = 'absent'
    else:
        outcome = 'same' if cue==start else 'earlier'
    hits = 0
    for hit in row['contacts'][1:]:
        if hit['speed']<=.05 or hit['rise']<.045:
            break
        hits += 1
    return dict(seed=row['seed'],offer=row['offer'],commands=len(trace),
                acquired=first('blade'),locked=first('locked'),changed=first('changed'),
                release=cue,start=start,outcome=outcome,powered=hits,history=kept)


def packed(data):
    return json.dumps(data,allow_nan=False,separators=(',',':')).encode()


def run_one(modules, g, mode):
    from . import host_delivery as host, renew_motion as base
    records, sessions, receipts = [], [], []
    with base.condition('cl1420','vision') as run, run.setup(g):
        play = run.play
        roster = list(play.offers(g))
        episode = play.episode
        @contextmanager
        def tap(*args):
            with episode(*args) as data:
                images = observe_images(play.sim.play.Images,modules,sessions)
                with patch.object(play.sim.play,'Images',images):
                    yield data
        with (patch.object(play,'offers',lambda _: [roster[j] for j in (0,1,8)]),
              patch.object(play,'episode',tap),study.schedule(host,mode,receipts),
              patch.object(play.sim.play,'save',lambda _, rows: records.extend(rows))):
            play.generate(g)
        path = study.path(g,mode)
        archived = play.sim.play.read(path)
    assert len(records)==len(sessions)==len(archived)==3
    assert receipts==json.loads((study.ROOT/f'active-{g}.json').read_bytes())['receipts'][mode]
    assert packed(records)==packed(archived), 'Changed baseline'
    rows = []
    for r, (a,b) in zip(records,sessions,strict=True):
        row = analyze(r,a)
        row['fixed'] = analyze(r,b)
        rows.append(row)
    print(g,mode,[(r['outcome'],r['fixed']['outcome'],r['start']) for r in rows],flush=True)
    return dict(room=g,clock=mode,sha256=sha256(packed(records)).hexdigest(),rows=rows)


def files():
    from . import desk_marks, host_delivery, renew_motion, separation, desk_cameras, session_play
    sources = [ROOT/'PROTOCOL.md',ROOT/'CONTROL.md',Path(__file__)]
    sources.extend(Path(m.__file__) for m in (study,gate,desk_marks,host_delivery,
                                               renew_motion,separation,desk_cameras,session_play))
    sources.append(Path(renew_motion.__file__).with_suffix('.cjs'))
    for g in range(4):
        sources.append(study.ROOT/f'active-{g}.json')
        sources.extend(study.path(g,mode) for mode in ('locked','uniform'))
    return {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in sources}


def generate(verify=False):
    target = ROOT/'results.json'
    costs = []
    result = dict(pins=files(), panels=[])
    with gate.pinned() as modules:
        result['git'] = modules.pins
        for mode in ('locked','uniform'):
            for g in range(4):
                if costs and study.cpu()+1.2*max(costs)>260:
                    break
                start = study.cpu()
                result['panels'].append(run_one(modules,g,mode))
                costs.append(study.cpu()-start)
    if verify:
        previous = json.loads(target.read_bytes())
        previous.pop('cpu')
        assert previous==result
    else:
        result['cpu'] = costs
        with target.open('x') as out:
            json.dump(result,out,allow_nan=False,separators=(',',':'))
            out.write('\n')
    print('Total CPU',study.cpu(),flush=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    generate(parser.parse_args().verify)
