"""CL718. Does the observed camera clock improve strikes on the moving surface?"""
from contextlib import contextmanager
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from . import flexible_desk as desk, desk_camera_score as camera
from .separation import Clearance, Images

ROOT = Path('artifacts/cl718_exposure_play')
ROLES = ('clock','regular','fixed','cold','hold')


@contextmanager
def engine(script='exposure_motor'):
    with subprocess.Popen(['node',f'scripts/continual/{script}.cjs'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True) as proc:
        def step(role, sample):
            proc.stdin.write(json.dumps(dict(role=role,sample=sample),allow_nan=False)+'\n')
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())
        try:
            yield step
        finally:
            proc.stdin.close()
            assert proc.wait()==0


def rig_for(mode, flexible):
    rig, sensor = camera.fixture(mode)
    if not flexible:
        rig = replace(rig,pitch_gain=0.,blade_gain=0.,mount_gain=0.)
    return rig, sensor


def trial(seed, role, mode, flexible, model, step, *, gate_type=Clearance, frequency=1.):
    rig, sensor = rig_for(mode, flexible)
    world = desk.World(rig,seed,'drop')
    world.flex.omega *= frequency
    image = Images(rig,sensor,seed,model)
    release, observer = gate_type(), desk.Vision()
    trace, detections = [], []
    for i in range(-15,46):
        now = i/30.
        samples = []
        for row,wrist in image.read(now,world.sample):
            hand = wrist['ball'] if wrist and now-wrist['stamp']<=.068 else None
            gate = release.observe(row,wrist,now)
            packet = observer.observe(row, hand)
            if packet:
                samples.append(dict(t=row['stamp']+.5,y=packet['y'],z=packet['z'],vz=packet['vz']))
            else:
                samples.append(None)
            detections.append(dict(gate=gate,ball=row['ball'],wrist=wrist,face=row['face']))
        obs = dict(samples=samples,allowed=release.allowed)
        output = step(role if i==-15 else None,obs)
        world.advance(i,output.pop('steps'))
        trace.append(dict(i=i,obs=obs,**output))
    return dict(seed=seed,role=role,mode=mode,flex=flexible,detections=detections,
                trace=trace,contacts=world.hits,end=world.end)


def save(path, data):
    path.write_bytes(gzip.compress((json.dumps(data,separators=(',',':'),allow_nan=False)+'\n').encode(),
                                   compresslevel=6,mtime=0))


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(index):
    import cv2
    cv2.setNumThreads(1)
    model = desk.residual.fit(desk.residual.pairs()[:4],False)
    start = process_time()
    results = []
    with engine() as step:
        for flex in (False,True):
            for role in ROLES:
                record = trial(71801+index,role,'moved' if index%2 else 'fast',flex,model,step)
                results.append(record)
                print(index,flex,role,[round(1000*h['speed']) for h in record['contacts'][:3]],flush=True)
    save(ROOT/f'case-{index}.json.gz',results)
    print('CPU',process_time()-start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
