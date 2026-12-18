"""CL454. Test the new body representation on the continuing physical trajectory."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import effect_mount as infer,one_contact as action,mount_view_trials as prior
from . import view_transfer as different
from .mount_view_trials import trials,sim,Load

ROOT = Path('artifacts/cl454_one_contact')
CASES = [(a,'high') for a in prior.ANGLES]+different.CASES


def run(slot):
    sys.setrecursionlimit(6000)
    start = process_time()
    from scripts.experimental import tt19_so101 as body
    from . import achieved_drop as base
    profile = Path(os.environ['WRIST_PROFILE'])
    case = Load('0000',0,32810000)
    twist,rig = CASES[slot]
    slow = slot>=3
    parent = (different.ROOT if slow else prior.ROOT)/f'original-{slot-3 if slow else slot}.json.gz'
    control = base._read(parent)
    assert base.digest(profile)==control['profile_sha256']
    report = infer.ROOT/'results.json'
    predicted = base._read(report)['rows'][slot]
    assert predicted['path']==str(parent)
    files = {ROOT/'PROTOCOL.md',Path(__file__),report,parent,infer.snapshot.ROOT/'checkpoint.json',
             infer.snapshot.ROOT/'table.npz',Path(prior.prior.fast.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (infer,infer.snapshot,action,prior,different,trials,sim,
                 prior.view,body,infer.reciprocal,prior.prior,prior.prior.fast,base.w.world))
    with ExitStack() as stack:
        with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(twist)):
            a,b,guard = trials.worlds(stack,base,case,profile,rig)
        stack.enter_context(patch.object(sim,'locate',prior.prior.locate))
        pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
        for name,cls in [('apply',action.Apply),('reverse',action.Reverse)]:
            driver,model = infer.attach(slow,cls)
            again,other = infer.attach(slow,cls)
            d = sim.evaluate(a,b,guard,case,driver.step,again.step,cap=180)
            assert model.signal==predicted['signal']==other.signal
            t = model.signal['when']
            ctrl = control['record']
            assert d['tape']['actions'][:t]==ctrl['tape']['actions'][:t]
            assert [v[:2] for v in d['history'][:t+1]]==[v[:2] for v in ctrl['history'][:t+1]]
            print(slot,name,model.signal,d['stats']['credited'],d['tape']['reason'],flush=True)
            base._write(ROOT/f'{name}-{slot}.json.gz',dict(case=asdict(case),record=d,
                    role=name,pins=pins,twist=twist,rig=rig,slow=slow,signal=model.signal,
                    profile_sha256=base.digest(profile),cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
