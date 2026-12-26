"""CL1356. Replay the three-environment stream changing only write selection."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import profile_evidence as model, response_group as prior
from .response_group import BOUNCE,profile,records,SOURCE

ROOT = Path('artifacts/cl1356_motor_evidence')


def run(g,games,desk):
    path = BOUNCE/'new'/'initial'/f'part-{g}.json.gz'
    with gzip.open(path) as f:
        sim = [(r['seed'],profile.native(records.convert(r))) for r in json.load(f)[:8]]
    points = [(i,prior.prior.prior.opening(games[i])) for i in range(6*g,6*g+6)]
    writes = []
    class Monitor(model.Memory):
        def finish(self):
            k = super().finish()
            writes.append(self.evidence)
            return k
    with patch.object(prior.prior.model,'Memory',Monitor):
        trial = prior.prior.run(prior.blocks(points,sim,desk,1,False))
    for block in trial.values():
        for row in block['rows']:
            row['log_relative'] = writes.pop(0)
    assert not writes
    return trial


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    base = json.loads(src.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(model.__file__),src,*map(Path,base['pins'])}
    with gzip.open(SOURCE) as f:
        games = json.load(f)['games']
    saved = profile.logs.recorded()
    assert {profile.logs.SOURCE:sha256(saved.encode()).hexdigest()}==base['recordings']
    desk = list(profile.logs.read(StringIO(saved)))
    runs = []
    for g,old in enumerate(base['table60_sim']['runs']):
        current = run(g,games,desk)
        for key in old:
            for a,b in zip(current[key]['rows'],old[key]['rows'],strict=True):
                assert a['key']==b['key']
                for score in ['all','early','coast']:
                    if b[score]:
                        for role in ('known','pooled','reset'):
                            assert np.isclose(a[score][role],b[score][role],rtol=0,atol=1.e-12)
        runs.append(current)
    d = dict(stats=prior.summarize(runs),runs=runs,recordings=base['recordings'],cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
