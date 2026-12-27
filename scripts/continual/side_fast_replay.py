"""CL1796. Validate two passive readers on the same reissued camera streams."""
from contextlib import contextmanager
from copy import deepcopy
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import side_fast as fast
from .side_fast import side_mass, side_mix

ROOT = Path('artifacts/cl1796_side_fast')
PLAN = '3844d45699c610b957c93900942f1dffe6bb0ff28404c5b2b5f2fb1d71caf6f3'
IDS = (4, 5, 6, 7, 22, 23, 24, 25, 26, 27)


def same(a, b):
    """Never allow a different decision even under numeric tolerance."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max((same(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, (list, tuple)):
        return max((same(x, y) for x, y in zip(a, b, strict=True)), default=0.)
    if isinstance(a, float):
        assert isinstance(b, float) and abs(a-b) <= 1.e-9
        return abs(a-b)
    assert a == b
    return 0.


def gates(data, offer):
    return {role:offer(data, role) for role in ('moving','rest')}


@contextmanager
def observers(host, actual, target, state, history, offer):
    readers = (side_mass.Reader(), fast.Reader())
    class Pair(host.Images):
        def read(self, *args, **kwargs):
            for row, wrist in super().read(*args, **kwargs):
                t = row['stamp']
                if t in actual:
                    im, mark = row['image'], actual[t]
                    if mark and len(state['views']) < 5:
                        state['views'].append((im.copy(), mark))
                    if t == target:
                        state.update(stamp=t, readers=deepcopy(readers), image=im.copy())
                    a, b = (reader.read(t, im, mark) for reader in readers)
                    old, new = readers
                    u, v = gates(a, offer), gates(b, offer)
                    error = max(same(a,b), same(u,v), same(old.history,new.history),
                                same(old.lessons,new.lessons))
                    if len(old.history) == 5 and mark:
                        for x,y in zip(old.setup, new.setup, strict=True):
                            np.testing.assert_array_equal(x,y)
                        assert old.pause == new.pause
                    history.append(dict(stamp=t, ordinary=mark is not None, prior=a, fast=b,
                                        gates=u, second_gates=v, lessons=len(old.lessons), error=error))
                yield row,wrist
    with patch.object(host, 'Images', Pair):
        yield


def run(i, files):
    from . import side_mix_images as source, side_mass_images as earlier, side_play as play
    assert i in IDS and source.digest(ROOT/'PROTOCOL.md') == PLAN
    mode = 'prior' if i < 24 else 'select'
    study = source.study
    cost = study.ROOT/f'cost-{mode}-{i}.json'
    path = study.ROOT/f'{mode}-{i}.json.gz'
    marks = source.ROOT/f'replay-{i}.json'
    memory = earlier.ROOT/f'areas-{i}.json'
    files.extend([cost, path, marks, memory, Path(source.__file__), Path(earlier.__file__),
                  Path(play.__file__), Path(study.__file__)])
    info, old, area = [json.loads(p.read_bytes()) for p in (cost, marks, memory)]
    for data in (info,old,area):
        assert all(source.digest(k)==v for k,v in data['pins'].items())
    original, = json.loads(gzip.decompress(path.read_bytes()))
    actual = {d['gate']['stamp']:d['ball'] for d in original['detections']}
    target = old['records'][1]['stamp']
    if i < 24:
        assert old['records'][1]['raw'] is None and not old['records'][1]['removed']
    state = dict(views=[])
    log, receipts, records, history, probes = [], [], {}, [], []
    score = source.score

    def check(im, setup, f):
        a = score(im, setup, f)
        b = {r:fast.locate(im, setup, f, r) if f is not None else None for r in source.ROLES}
        expected = {k:v['mark'] for k,v in a['answers'].items()}
        probes.append(dict(hash=a['hash'], prior=expected, fast=b, error=same(expected,b)))
        return a

    def verify(dst, data):
        assert dst == path
        assert json.loads(json.dumps(data, allow_nan=False)) == [original]

    with (study.config(mode), study.trial.condition(i,mode,receipts,log) as ctx,
          source.capture(original['detections'], records),
          observers(source.host_delivery,actual,target,state,history,play.offer),
          patch.object(source,'score',check),patch.object(ctx.play.sim.play,'save',verify)):
        ctx.play.generate(study.trial.group(i))
    assert json.loads(json.dumps(log)) == info['log']
    assert json.loads(json.dumps(receipts)) == info['receipts']
    assert len(probes) == 15 and len(history) == len(actual)
    lookup = {x['stamp']:x for x in history}
    for j, (ref, learned) in enumerate(zip(old['records'], area['records'], strict=True)):
        t = ref['stamp']
        previous = lookup[t]['prior']
        assert t == learned['t'] and previous['area'] == learned['area']
        assert previous['n'] == learned['n'] and previous['forecast'] == ref['forecast']
        for k, kind in enumerate(source.KINDS):
            q = probes[5*j+k]
            item = ref['evidence'][kind]
            assert q['hash'] == item['hash']
            assert q['prior'] == {role:v['mark'] for role,v in item['answers'].items()}
            q.update(slot=j, kind=kind)
            for version in ('prior','fast'):
                q[version+'_gates'] = gates(dict(previous, mark=q[version]['learn']), play.offer)
            q['error'] = max(q['error'],same(q['prior_gates'], q['fast_gates']))
    if i < 24:
        assert lookup[target]['gates']['moving'] is not None
    evidence = dict(index=i, seed=original['seed'], commands=len(original['trace']),
                    history=history, probes=probes)
    return evidence, state
