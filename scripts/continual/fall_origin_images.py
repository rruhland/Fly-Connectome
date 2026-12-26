"""CL1635. Matched synthetic displays, no motor or live launcher."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import cv2

from . import desk_marks, earlier_reference as age, support_regression as complete
from .earlier_reference import fresh, panel, ready_gate

ROOT = Path('artifacts/cl1635_fall_origin')
CORE = ('drop', 'nudge', 'swap30', 'fast')
KINDS = CORE + tuple(k for k in fresh.KINDS if k not in CORE)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def baseline():
    originals, checks, files = {}, {}, []
    for g in range(8):
        f = fresh.ROOT/f'room-{g}.json.gz'
        files.append(f)
        for row in read(f)['rows']:
            if row['seed'] == 162600+g:
                originals[g, row['kind']] = row
    for root in (age.ROOT, complete.ROOT):
        for slot in range(4):
            path = root/f'block-{slot}.json.gz'
            files.append(path)
            for pair in read(path)['rows']:
                a = pair['earlier']
                if a['seed'] >= 162600:
                    checks[a['seed']-162600, a['kind']] = pair
    assert len(checks) == 88 and checks.keys() == originals.keys()
    return originals, checks, files


def trial(g, kind, model, modules, originals, checks):
    reads = []
    wrist = desk_marks.LightTrack()
    original = fresh.motion_case

    def motion(seed, target):
        scene = original(seed, target)
        if kind == 'fast':
            assert target == 'nudge'
            scene.nudge = .030/.064
            scene.arrival = scene.deadline(target)
        return scene

    class Capture(ready_gate.Shadow):
        def observe(self, now, table, arm):
            super().observe(now, table, arm)
            side = [dict(t=t, digest=sha256(im.tobytes()).hexdigest()) for t, im in table]
            hand = [dict(t=t, digest=sha256(im.tobytes()).hexdigest(), mark=wrist.locate(t, im))
                    for t, im in arm]
            reads.append(dict(read=now, side=side, wrist=hand))

    with (patch.object(fresh, 'motion_case', motion), patch.object(ready_gate, 'Shadow', Capture),
          patch.object(panel.sense, 'Support', age.Compare)):
        r = fresh.trial(g, 'nudge' if kind == 'fast' else kind, model, modules)
    if kind != 'fast':
        a = age.assess(r, originals[g, kind], True)
        assert json.loads(json.dumps(a, allow_nan=False)) == checks[g, kind]
        cue = a['earlier']['times']['both']
    else:
        inputs = [dict(f, support=f['support'] and f['support']['earlier']) for f in r['features']]
        cue = age.grade.grade(dict(r, features=inputs))['times']['both']
    delivered = [(row['read'], im) for row in reads for im in row['side']]
    for (now, im), f in zip(delivered, r['features'], strict=True):
        assert (now, im['t']) == (f['read'], f['stamp'])
        im['mark'] = f['mark']
    locks = [z['gate']['read'] for z in r['history'] if z['lock']]
    return dict(kind=kind, reads=reads, locks=locks, bilateral=cue,
                **{k:r[k] for k in ('seed','prefix','ready','research','release','deadline')})


def main():
    cv2.setNumThreads(1)
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4], False)
    originals, checks, files = baseline()
    files.extend([ROOT/'PROTOCOL.md', Path(__file__), *(Path(m.__file__) for m in
                 (fresh, fresh.offsets, panel, panel.separation, age, complete, age.grade,
                  age.observer, age.observer.core, age.timing, age.timing.envelope,
                  panel.identity_gap, ready_gate, desk_marks, panel.optics, panel.scene,
                  panel.panel, panel.support_relock, panel.panel.residual, panel.ready_texture))])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    spent = []
    with ready_gate.pinned() as modules:
        pins.update(modules.pins)
        for kind in KINDS:
            cost = process_time()
            if spent and cost+max(spent)*(1.7 if kind == 'abort' else 1.1) >= 282:
                break
            rows = []
            for g in range(8):
                item = trial(g, kind, model, modules, originals, checks)
                assert item['prefix'] == originals[g, 'drop']['prefix']
                rows.append(item)
                print(kind, g, round(process_time(), 2), flush=True)
            elapsed = process_time()-cost
            spent.append(elapsed)
            block = dict(rows=rows, pins=pins, cpu=elapsed, cumulative_cpu=process_time())
            with (ROOT/f'{kind}.json.gz').open('xb') as f:
                raw = json.dumps(block, allow_nan=False, separators=(',', ':')).encode()
                f.write(gzip.compress(raw, mtime=0))


if __name__ == '__main__':
    main()
