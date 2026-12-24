"""CL781. Cross saved CL778 openings in the original CL775 low-law evaluator."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import assisted_opening as teacher

ROOT = Path('artifacts/cl781_cross_blade')
sim = teacher.sim


def cases(part):
    """Keep recipient order. A donor is always from the other blade on this seed."""
    path = teacher.ROOT / f'part-{part}.json.gz'
    hashes = json.loads((teacher.ROOT / 'results.json').read_text())['hashes']
    assert sha256(path.read_bytes()).hexdigest() == hashes[str(path)]
    rows = sim.play.read(path)
    index = {(r['seed'], r['flex'], r['role']): r for r in rows}
    assert len(index) == len(rows) == 8
    for ref, _ in teacher.original(part):
        key = sim.conditions(ref['seed'] - 77501, ref['flex'])
        assert all(ref[k] == v for k, v in key.items())
        for role in teacher.ROLES:
            own = index[ref['seed'], ref['flex'], role]
            donor = index[ref['seed'], not ref['flex'], role]
            assert all(own[k] == v for k, v in key.items())
            assert all(donor[k] == v for k, v in dict(key, flex=not ref['flex']).items())
            yield key, ref, own, donor


def run(part):
    import cv2

    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    rows = []
    with patch.object(sim.motor.long_offer, 'LAST', 59), \
            patch.object(sim.play.desk, 'World', sim.law('low')), \
            sim.play.engine(teacher.SCRIPT) as engine:
        for key, _, _, donor in cases(part):
            plan = donor['plan']
            trial = sim.motor.offer(key, donor['role'], model, teacher.exchange(engine, plan))
            rows.append(dict(trial, plan=plan, source_flex=donor['flex']))
    sim.play.save(ROOT / f'part-{part}.json.gz', rows)
    print('part', part, 'Python CPU', process_time() - start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
