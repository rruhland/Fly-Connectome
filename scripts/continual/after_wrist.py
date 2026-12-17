"""CL415. Fork the learned motor after one first drop or the preceding table history."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import achieved_drop as trial,achieved_drop_score as audit
from .achieved_drop import table,digest,_write
from .achieved_games import game,replay,allocation

ROOT = Path('artifacts/cl415_after_wrist')
ROLES = ('omit','carry')


def forks(files,carry):
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    start = process_time()
    warm,ids,_ = table.study.train(files)
    post = table.finish(arm,warm,files)
    tests = set(game.deck_for(files)['fingerprints'])
    assert tests.isdisjoint(map(str,ids)) and tests.isdisjoint(table.load(allocation.ALLOCATION,files)['deck']['fingerprints'])
    if not carry:
        return [post]*8,process_time()-start
    scores = table.load(trial.ROOT/'results.json',files)
    assert scores['stats']['online']['invalid']==0
    models = []
    for slot in range(4):
        d = table.load(trial.ROOT/f'case-{slot}.json.gz',files)
        for group in d['rows']:
            r = group['online']
            assert not r['proof'].get('invalid')
            p = trial.Player(arm,np.array(r['limits']),d['factor'],('online',post))
            for x,q,u,*_ in r['history']:
                np.testing.assert_array_equal(p.step(x,np.array(q)),u)
            m = p.model
            m.reset()
            record = scores['rows'][len(models)]['online']
            assert m.n-post.n==record['writes'] and record['seed']==r['trial']['seed']
            models.append(m)
    assert len(models)==8
    return models,process_time()-start


class Rally(table.study.Rally):
    def __init__(self,arm,models):
        super().__init__(arm,'online',models[0])
        self.models = models
        self.i = 0

    def begin(self,sign):
        if self.i%3==0:
            self.player = table.study.Player(self.player.arm,'online',self.models[self.i//3])
        self.i += 1
        super().begin(sign)


@contextmanager
def context(slot):
    files = {Path(m.__file__) for m in (trial,audit,table,table.study,game,replay,table.study.skill,
                                       table.study.practice,trial.actor,trial.job,trial.w)}
    files.add(Path(__file__))
    models,cpu = forks(files,slot==1)
    def build(arm,role):
        assert role==ROLES[slot]
        return Rally(arm,models)
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,dict(d,starting=[m.n for m in models],restore_cpu=cpu))
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=build,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES,_write=save)):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context(s%2):
        (game.run if s<2 else replay.run)(s%2)
