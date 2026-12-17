"""CL401. Native trials on a fixed motor response manifold."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import rate_population as agent,active_revision_trials as old
from .active_revision_trials import cuts,job,agent as revision,digest,_read,_write

ROOT = Path('artifacts/cl401_rate_population')


def run(slot):
    ref = old.ROOT/f'case-{slot}.json.gz'
    data = _read(ref)
    assert all(digest(k)==v for k,v in data['pins'].items())
    rows = iter(data['rows'])
    def requests(player,arm,shift,h,r):
        f = old.forecast(player,h,r)
        return revision.movement(player,arm,shift,f,np.asarray(r['estimate']),h['q'],h['ref'],r['sign'])
    def commands(player,h,raw):
        previous = next(rows)
        np.testing.assert_array_equal(previous['u'][0],raw)
        return agent.proposals(raw)
    def save(path,d):
        assert next(rows,None) is None
        for u,v in zip(d['rows'],data['rows'],strict=True):
            assert (u['id'],u['leg'])==(v['id'],v['leg'])
            assert u['outcomes'][0]==v['outcomes'][0]
        for f in {ref,Path(__file__)}|{Path(m.__file__) for m in (agent,old,cuts,cuts.base,job,revision,revision.fast)}:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(job,ROOT=ROOT,source=cuts,requests=requests,commands=commands,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
