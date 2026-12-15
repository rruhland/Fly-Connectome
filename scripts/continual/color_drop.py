"""CL267. Matched wrist-only drops under changed dynamics, color and outages."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import color_replay as paired
from .color_replay import job,world,venue,detector,WHITE,vector,digest,_read,_write
from .mapping_drop import old,drop

ROOT = Path('artifacts/cl267_color_drop')
IDS = (0,3,4,7,9,10,13,14)
SEED = 31767000
PROFILES = [dict(zip(drop.FIELDS,p,strict=True)) for p in (
    (.965,1.075,1.19,.92,1.18,.96,1.09,2),(1.045,.945,1.25,.91,.91,1.13,.93,1))]
ROLES = ('six','gap','zero','one','vision','stock','orange_six','orange_zero')


def correction(role):
    return 'six' if role in ('gap','stock') else role.removeprefix('orange_')


class Sensor:
    def __init__(self,role):
        self.role = role
        self.raw = []
        self.count = 0
        self.start = None

    def __call__(self,image):
        z = detector.orange(image) if self.role=='stock' else detector.automatic(image)
        i = len(self.raw)
        self.raw.append(vector(z))
        if self.role=='gap' and self.count==12 and self.start is None:
            self.start = i
        if self.start is not None and i<self.start+6:
            return None
        self.count += int(z is not None)
        return z


def setup(idx):
    panel,pos = divmod(idx,8)
    slot,p = job.KEYS[pos]
    return panel,pos,slot,PROFILES[p]


def run(idx):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental import tt1060_bounce_world as physics
    start = process_time()
    assert idx in IDS
    panel,pos,slot,profile = setup(idx)
    files = {ROOT/'PROTOCOL.md',Path(__file__),paired.ROOT/'results.json',
             Path('scripts/experimental/tt29_fast_camera.cpp'),Path('scripts/experimental/tt29_fast_camera.py')}
    files.update(Path(m.__file__) for m in (world,study,audit,physics,paired,venue,detector,job))
    z,reader = job.load(files)
    guard = job.geometry(slot,panel,files,audit)
    bank = job.banks(z,panel,pos)
    original = job.table_commands(bank,z['images'][panel,:,0])
    with patch.object(old,'ANGLES',job.CATALOGS[panel].TOOLS),old.scene(slot):
        w,other = [world.WristWorld(view='wrist',physics=profile) for _ in range(2)]
    frames = {}
    with closing(w),closing(other),patch.object(old,'CAP',job.CAP):
        for m in (w.arena.model,other.arena.model):
            job.verify_camera(m,guard,profile)
        for role in ROLES:
            hue = 'orange' if role.startswith('orange_') else 'white'
            color = WHITE if hue=='white' else venue.BALL_ORANGE
            sensor = Sensor(role)
            with patch.object(venue,'BALL_ORANGE',color):
                w.reset(SEED+idx)
                frame = w.rgb()['wrist']
                if hue not in frames:
                    frames[hue] = frame.copy()
                np.testing.assert_array_equal(frames[hue],frame)
                moves,aligned = job.moves(bank,reader,frame,np.nan)
                amount = moves[correction(role)]
                with old.controller(amount),patch.object(world,'_sight',sensor):
                    d = drop.j.play(study,w,frame,0,'frozen')
                    drop.j.reissue(study,d)
                np.testing.assert_array_equal(w.arena.model.geom('ball').rgba[:3],np.array(color,np.float32))
            proof = drop.j.s.base.verify(other,d['trial'],guard,audit)
            path = ROOT/f'{idx}-{role}.json.gz'
            files.add(path)
            _write(path,dict(**d,method=role,amount=amount,aligned=aligned,raw=sensor.raw,
                             gap=sensor.start,proof=proof))
            print(idx,role,d['trial']['score'],d['trial']['reason'],sensor.start,round(process_time()-start,1),flush=True)
    np.testing.assert_array_equal(original,job.table_commands(bank,z['images'][panel,:,0]))
    for k,v in job.banks(z,panel,pos).items():
        np.testing.assert_array_equal(v,bank[k])
    path = ROOT/f'first-{idx}.npz'
    files.add(path)
    np.savez_compressed(path,**frames)
    _write(ROOT/f'run-{idx}.json',dict(cpu=process_time()-start,table=original.tolist(),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
