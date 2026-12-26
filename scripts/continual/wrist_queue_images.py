"""CL1423. Additional stationary negatives and free releases at slow cadence."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import local_contrast_panel as scene,sparse_camera as slow

ROOT = Path('artifacts/cl1423_wrist_queue')
FIRST = 142301


def batch(i):
    import cv2
    cv2.setNumThreads(1)
    t = process_time()
    model = scene.sim.play.desk.residual.fit(scene.sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(scene.host.CAL.read_text())['cutoff_ms']
    seed = FIRST+i
    log = []
    # Set only the camera clock selection. Every second wrist has a 48 ms period.
    with (patch.object(slow.base,'FIRST',seed-9*(i%2)),slow.capture(log,True),scene.host.delivery(cost)):
        rows = [scene.fresh(seed,k,model) for k in scene.POS+scene.NEG+(scene.TWIN,)]
    for r,h in zip(rows,log,strict=True):
        assert h['seed']==seed
        r['events'] = h['events']
        r.pop('roles')
    assert all(rows[0][k]==rows[-1][k] for k in ('events','frames','digests'))
    slow.archive.save(ROOT/f'part-{i}.json.gz',rows)
    return process_time()-t


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(batch,range(8))))
