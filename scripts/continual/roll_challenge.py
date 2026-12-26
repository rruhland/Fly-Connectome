"""CL1149. Orient the decoded external frame after all overlaid distractors."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import blade_roll as fit,wall_challenge as old
from .wall_challenge import sim,panel,scene,host,backdrop

ROOT = Path('artifacts/cl1149_roll_challenge')


def path(i):
    return ROOT/f'raw-{i}.json.gz'


def render(i):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(host.CAL.read_text())['cutoff_ms']
    archive = sim.play.read(old.path('light',i))
    original = panel.render.Offer.overlay
    def orient(self,k,t,image):
        original(self,k,t,image)
        digests[k].update(image.tobytes())
        if k:
            return
        if not readings:
            raw = fit.observe(image)
            readings.append(dict(raw=raw,stamp=t,angle=fit.clip(raw['angle']) if raw else 0.))
        if readings[0]['angle']:
            h,w = image.shape[:2]
            matrix = cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),readings[0]['angle'],1.)
            image[:] = cv2.warpAffine(image,matrix,(w,h),borderMode=cv2.BORDER_REPLICATE)
    data = []
    with (host.delivery(cost),patch.object(scene,'wall',lambda lens,room:backdrop.wall(lens,room,'light')),
          patch.object(panel.study,'METHODS',dict(original=panel.study.METHODS['original'])),
          patch.object(panel.render.Offer,'overlay',orient)):
        for ref in archive:
            digests = [sha256(),sha256()]
            readings = []
            row = panel.fresh(ref['seed'],ref['kind'],model)
            before = [h.hexdigest() for h in digests]
            assert before==ref['digests'] and row['digests'][1]==before[1]
            data.append(dict(row,level=readings[0],before=before))
    sim.play.save(path(i),data)
    print(i,flush=True)
    return process_time()-start


def main(replay):
    start = process_time()
    source = old.ROOT/'results.json'
    previous = json.loads(source.read_text())
    before = previous['data']['light']
    if replay:
        cpu = json.loads((ROOT/'results.json').read_text())['generation']
    else:
        with ProcessPoolExecutor(4) as pool:
            cpu = sum(pool.map(render,range(8)))
    files = {Path(__file__),Path(fit.__file__),Path(old.__file__),ROOT/'PROTOCOL.md',
             source,*map(Path,previous['pins']),*[path(i) for i in range(8)]}
    rows = []
    for i in range(8):
        records = sim.play.read(path(i))
        for r,ref in zip(records,sim.play.read(old.path('light',i)),strict=True):
            assert r['before']==ref['digests'] and r['level']['stamp']==r['frames'][0]['gate']['stamp']
        rows.extend(records)
    result = old.audit(rows)
    changes = {k:dict(added=sorted(set(result[k])-set(before[k])),lost=sorted(set(before[k])-set(result[k])))
               for k in ('wrong','timely')}
    d = dict(previous=before['counts'],result=result,changes=changes,generation=cpu,cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['previous'],result['counts'],changes,d['cpu'])


if __name__=='__main__':
    main('--replay' in sys.argv)
