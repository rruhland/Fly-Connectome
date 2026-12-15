"""CL299. Extend wrist-only white-ball transfer under matched motor controls."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import color_drop as prior
from .color_drop import job,world,venue,detector,WHITE,old,drop,IDS,SEED,digest,_read,_write

ROOT = Path('artifacts/cl299_long_drop')
ROLES = ('frozen','online','table','zero_lead','one','absent','reversed')
CAP = 720


def correction(moves,role):
    if role=='one':
        return moves['one']
    if role=='absent':
        return 0.
    return moves['six']*(-1 if role=='reversed' else 1)


def prefix(d,source):
    assert source['trial']['ticks']==120
    assert d['history'][:120]==source['history']
    for key in ('actions','events'):
        before = source['trial'][key]
        assert d['trial'][key][:len(before)]==before


def play(study,w,frame,role,amount):
    actors = []
    create = study.actor
    timing = dict(table='table',zero_lead='zero').get(role,'three')
    def build(camera,limits,mode):
        assert mode=='three'
        a = create(camera,limits,timing)
        actors.append(a)
        return a
    sensor = prior.Sensor('six')
    with (old.controller(amount),patch.object(world,'_sight',sensor),
          patch.object(study,'actor',build)):
        d = drop.j.play(study,w,frame,0,'frozen' if role=='frozen' else 'carry')
        drop.j.reissue(study,d)
    a,b = actors
    delay = a.bounce.delay
    assert delay==b.bounce.delay
    if timing!='table':
        assert delay==(.05 if timing=='three' else 0.)
    return dict(**d,method=role,amount=amount,raw=sensor.raw,delay=delay)


def run(idx):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental import tt1060_bounce_world as physics
    start = process_time()
    assert idx in IDS
    panel,pos,slot,profile = prior.setup(idx)
    image = prior.ROOT/f'first-{idx}.npz'
    source = prior.ROOT/f'{idx}-six.json.gz'
    meta = prior.ROOT/f'run-{idx}.json'
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),image,source,meta,study.PLAN,
             Path('scripts/experimental/tt29_fast_camera.cpp'),Path('scripts/experimental/tt29_fast_camera.py')}
    files.update(Path(m.__file__) for m in (world,study,study.C,study.E,study.E.T.B.N.M,
                 audit,physics,prior,prior.paired,venue,detector,job))
    z,reader = job.load(files)
    guard = job.geometry(slot,panel,files,audit)
    bank = job.banks(z,panel,pos)
    original = job.table_commands(bank,z['images'][panel,:,0])
    with patch.object(old,'ANGLES',job.CATALOGS[panel].TOOLS),old.scene(slot):
        w,other = [world.WristWorld(view='wrist',physics=profile) for _ in range(2)]
    with closing(w),closing(other),patch.object(old,'CAP',CAP),patch.object(venue,'BALL_ORANGE',WHITE):
        for m in (w.arena.model,other.arena.model):
            job.verify_camera(m,guard,profile)
        with np.load(image) as f:
            reference = f['white']
        for role in ROLES:
            w.reset(SEED+idx)
            frame = w.rgb()['wrist']
            np.testing.assert_array_equal(reference,frame)
            moves,aligned = job.moves(bank,reader,frame,np.nan)
            d = play(study,w,frame,role,correction(moves,role))
            proof = drop.j.s.base.verify(other,d['trial'],guard,audit)
            path = ROOT/f'{idx}-{role}.json.gz'
            files.add(path)
            _write(path,dict(**d,aligned=aligned,proof=proof))
            if role=='frozen':
                prefix(_read(path),_read(source))
            print(idx,role,d['delay'],d['trial']['score'],d['trial']['reason'],round(process_time()-start,2),flush=True)
    np.testing.assert_array_equal(original,job.table_commands(bank,z['images'][panel,:,0]))
    for k,v in job.banks(z,panel,pos).items():
        np.testing.assert_array_equal(v,bank[k])
    _write(ROOT/f'run-{idx}.json',dict(cpu=process_time()-start,table=original.tolist(),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    for i in sys.argv[1:]:
        run(int(i))
