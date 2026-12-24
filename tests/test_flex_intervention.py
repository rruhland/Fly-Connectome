from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import flex_intervention as study


def test_translation_uses_current_normal_and_actual_interval():
    a = SimpleNamespace(rotation=np.eye(3), base=np.zeros(3))
    b = SimpleNamespace(rotation=np.eye(3)[:, [1, 2, 0]], base=np.array([.002, .003, .004]))
    world = SimpleNamespace(times=[.011, .013], frames=[a, b], rig=SimpleNamespace(face=lambda f: f.base))
    assert study.translation(world, .013) == pytest.approx(1000.)


def test_fixed_write_panel_and_accounting():
    report = json.loads((study.cl753.ROOT/'results.json').read_text())
    data = json.loads((study.ROOT/'results.json').read_text())
    rows = data['records']
    assert [r['seed'] for r in rows] == report['effects']['single']['pair']['lost']
    assert len(data['hashes']) == 8
    for path, digest in data['hashes'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    ref = {(r['seed'], r['flex']): r for r in report['records'] if r['kind'] == 'single'}
    for row in rows:
        hits = row['hits']
        for key, flex in [('rr', False), ('ff', True)]:
            original = ref[row['seed'], flex]
            speed, rise, _, t = original['contacts'][2]
            h = hits[key]
            assert (speed, rise, t) == (h['local_mm_s'], h['rise_mm'], h['time_s'])
            assert original['active'][2] == h['active']
        for h in hits.values():
            assert h['active'] == (h['local_mm_s'] > 50 and h['rise_mm'] >= 45)
        delta = hits['ff']['local_mm_s']-hits['rr']['local_mm_s']
        d = row['effect_mm_s']
        assert d == study.effects(row['translation_mm_s'], delta)
        for order in [('earlier', 'bending'), ('bending_first', 'earlier_after_bending')]:
            assert sum(d[k] for k in ('commands', *order, 'angular')) == pytest.approx(delta)
    scores = study.summarize(rows)
    assert scores == data['scores']
    assert scores['local_mm_s']['rf']['above_50'] == 0
    assert scores['local_mm_s']['fr']['above_50'] == 12
    assert scores['translation_mm_s']['earlier']['above_50'] == 10
    assert scores['translation_mm_s']['bent_later']['above_50'] == 1
