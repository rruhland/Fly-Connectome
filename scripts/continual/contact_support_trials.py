"""CL451. Add one scalar transfer channel to the CL449 trial."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import async_views_trials as original,contact_support as mechanism

ROOT = Path('artifacts/cl451_contact_support')
ROLES = ('learned','shuffle','unit')


def run(slot):
    from . import achieved_drop as base
    restore = original.snapshot.restore
    source = base.optical.DATA
    mode = ('aligned','outside')[slot//2]
    with np.load(source) as z:
        gains = dict(learned=mechanism.estimate(z),shuffle=mechanism.estimate(z,True),unit=1.)
    write = base._write
    extra = [Path(__file__),Path(original.__file__),Path(mechanism.__file__),source]
    for role in ROLES:
        def initialize(*args,**kwargs):
            instance = restore(*args,**kwargs)
            if kwargs.get('slow'):
                instance.player = mechanism.Player(instance.player,gains[role])
            return instance
        def save(path,data):
            for f in extra:
                data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
            assert data['role']==mode
            data.update(gains=gains,correction=role)
            write(ROOT/f'{role}-{slot}.json.gz',data)
            print(slot,mode,role,gains[role],data['record']['stats']['credited'],flush=True)
        with (patch.object(original,'ROOT',ROOT),patch.object(original.vision,'ROLES',(mode,)),
              patch.object(original.snapshot,'restore',initialize),patch.object(base,'_write',save)):
            original.run(slot%2)


if __name__=='__main__':
    run(int(sys.argv[1]))
