"""CL390. Apply a calibrated command mapping to previously separate inputs."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import motor_dictionary_fit as fit
from .motor_dictionary_fit import ROOT,job,learn,source,NAMES,digest,_read,_write

ROLES = ('primary','static','polar','static_polar','frozen','supplied')


def matrices(slot):
    data = _read(ROOT/'fit.json.gz')
    assert data['passed'] and all(digest(k)==v for k,v in data['pins'].items())
    prior = _read(source.ROOT/'results.json')['rows']
    matrix = fit.maps(prior,data['examples'])[slot]
    np.testing.assert_array_equal(matrix,data['estimates'][slot])
    raw = np.asarray(prior[NAMES[slot]]['estimate'])
    return dict(primary=matrix,static=raw,polar=learn.polar(matrix),static_polar=learn.polar(raw),
                frozen=np.eye(5))


def run(slot):
    memory = matrices(slot)
    class Fixed:
        def __init__(self,name,unused):
            self.name = name

        def read(self):
            return memory[self.name]

        def update(self,*args):
            pass
    def save(path,d):
        for f in (Path(__file__),ROOT/'fit.json.gz',Path(fit.__file__),Path(learn.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        d['roles'] = ROLES
        _write(path,d)
    with patch.multiple(job.learner,ROLES=ROLES,Map=Fixed),patch.multiple(job,ROOT=ROOT,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
