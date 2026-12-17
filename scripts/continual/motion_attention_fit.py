"""CL404. Supervised training on distinct practice queries only."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import active_revision_trials as trial,motor_neighborhood as practice
from .active_revision_trials import agent,cuts,job,digest,_read,_write

ROOT = Path('artifacts/cl404_motion_attention')
SIGMA = np.array([.065,.045,.042,.22,.24,.27])


def variants(f,sign,uid,leg):
    rng = np.random.default_rng([404,uid,leg])
    yield np.r_[f,sign]
    for i in range(15):
        x = f+SIGMA*rng.normal(size=6)
        x[2] = max(.22,x[2])
        yield np.r_[x,(-sign if i%2==0 else sign)]


def fit(slot):
    from scripts.experimental import tt1065_rotary_transfer as body
    begin = process_time()
    source = practice.ROOT/f'case-{slot}.json.gz'
    files = {Path(__file__),source,ROOT/'PROTOCOL.md',job.motor.BANK,body.MODEL,job.forecast.optics.gap.DATA}
    files.update(Path(v.__file__) for v in (trial,agent,cuts,cuts.base,practice,job,body,job.motor,job.motor.path,
        agent.fast,agent.fast.ensemble,agent.fast.ensemble.center,agent.policy,agent.policy.table))
    data = _read(source)
    assert all(digest(k)==v for k,v in data['pins'].items())
    m,arm,shift = job.motor.Motor(False),body.Arm(),job.load_shift()
    ids,keys,values = [],[],[]
    for (_,p,t,j,r,h),row in zip(cuts.base.cases(slot,files),data['rows'],strict=True):
        uid = p['card']['id']
        assert (uid,j)==(row['id'],row['leg']) and r['estimate']==[0.,0.]
        f = trial.forecast(m,h,r)
        for i,k in enumerate(variants(f,r['sign'],uid,j)):
            u = agent.movement(m,arm,shift,k[:6],np.zeros(2),h['q'],h['ref'],k[-1])
            if not i:
                np.testing.assert_array_equal(u,row['u'][5])
            ids.append([uid,j,i])
            keys.append(k)
            values.append(u)
    out = ROOT/f'train-{slot}.npz'
    np.savez_compressed(out,ids=ids,keys=keys,values=values)
    files.add(out)
    _write(out.with_suffix('.json'),dict(cpu=process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def load(files):
    arrays = []
    for slot in range(4):
        path = ROOT/f'train-{slot}.npz'
        src = path.with_suffix('.json')
        files.update((src,path))
        assert all(digest(k)==v for k,v in _read(src)['pins'].items())
        with np.load(path) as z:
            arrays.append(tuple(z[k] for k in ('ids','keys','values')))
    ids,keys,values = map(np.vstack,zip(*arrays))
    assert len(set(map(tuple,ids)))==len(ids)==1120
    return ids,keys,values


if __name__=='__main__':
    fit(int(sys.argv[1]))
