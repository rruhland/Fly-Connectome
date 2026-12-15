"""CL197. Carry only the gain distribution to a wrist-only simulated first release."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import single_drop as prior, mapping_games as games, mapping_games_score as player
from .single_drop import drop,old,digest,_read,_write

ROOT = Path('artifacts/cl197_mapping_drop')
CAP = 120
SEED = 31697000
PROFILES = [dict(zip(drop.FIELDS,p,strict=True)) for p in (
    (.935,1.145,1.215,.905,1.155,.915,1.055,1),(1.075,.905,1.175,.935,.875,1.125,.935,2))]
ROLES = ('six','one','wins','faults','zero','vision','measured')
CATALOGS = (games.archive.job,games.fresh)
KEYS = games.games.old.schedule()[:8]


def load(files):
    meta = games.ROOT/'checks.json'
    files.update([games.DATA,meta,ROOT/'PROTOCOL.md',Path(__file__)])
    files.update(Path(m.__file__) for m in (games,games.fit,games.practice,games.fit.ray,
                 games.fit.previous,games.fit.prior,player,prior,old,old.fit.sim,drop,drop.j,
                 drop.j.s,drop.j.s.base,drop.j.s.feedback))
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    with np.load(games.DATA) as f:
        z = dict(f)
    return z,games.practice.reader(files)


def history(panel,pos):
    return 32*((5*pos+3*panel)%8)+(7*pos+11*panel)%32


def moves(banks,reader,frame,measured):
    # No release, grip identity or dynamics argument is available to this function.
    mask = games.fit.previous.mask(frame)
    aligned = games.fit.edges(mask) is not None
    x = games.image_axis(reader,frame,banks['coef'])[0]
    result = {k:float(np.clip(.06*(banks[k]@games.GAIN)*x,-.24,.24)) for k in ROLES[:4]}
    result.update(zero=0.,vision=reader.model.predict(prior.prior.feature(frame)),
                  measured=float(measured) if np.isfinite(measured) else 0.)
    return result,aligned


def banks(z,panel,pos):
    idx = history(panel,pos)
    return dict(coef=z['coef'].copy(),**{k:z[k][idx].copy() for k in ROLES[:4]})


def table_commands(bank,images):
    return np.stack([player.issue(k,bank[k][None],v) for k in ROLES[:4] for v in images])


def geometry(slot,panel,files,audit):
    catalog = CATALOGS[panel]
    with patch.object(old,'ANGLES',catalog.TOOLS),old.scene(slot):
        guard = audit.audit_cad()
    path = catalog.ROOT/f'case-{slot}/zero/direct/geometry.json'
    files.add(path)
    settings = old.fit.sim.check(guard.model,catalog.TOOLS[slot]/.06)
    assert settings==_read(path)['settings']
    return guard


def verify_camera(m,guard,profile):
    for name in ('pos','quat','size'):
        np.testing.assert_allclose(getattr(m.geom('learner_racket'),name),
                                   getattr(guard.model.geom('learner_racket'),name))
    np.testing.assert_allclose(m.body('learner_paddle').mass,[.115*profile['paddle_mass']])
    np.testing.assert_allclose(m.body('learner_wrist_camera').pos,[.006,.054,-.035])
    assert m.camera('tt19_wrist').fovy[0]==124.
    parent = int(m.camera('tt19_wrist').bodyid[0])
    assert parent==m.body('learner_wrist_camera').id
    while parent and parent!=m.body('learner_gripper').id:
        parent = int(m.body_parentid[parent])
    assert parent


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental import tt1061_wrist_bounce as world,tt1060_bounce_world as physics
    start = process_time()
    files = {Path(x.__file__) for x in (study,audit,world,physics)}
    z,reader = load(files)
    rows = []
    for panel,catalog in enumerate(CATALOGS):
        guard = geometry(slot,panel,files,audit)
        for i,profile in enumerate(PROFILES):
            pos = KEYS.index((slot,i))
            idx = 8*panel+pos
            bank = banks(z,panel,pos)
            original = table_commands(bank,z['images'][panel,:,0])
            with patch.object(old,'ANGLES',catalog.TOOLS),old.scene(slot):
                w,other = [world.WristWorld(view='wrist',physics=profile) for _ in range(2)]
            with closing(w),closing(other),patch.object(old,'CAP',CAP):
                for m in (w.arena.model,other.arena.model):
                    verify_camera(m,guard,profile)
                for j,role in enumerate(ROLES):
                    w.reset(SEED+idx)
                    rgb = w.rgb()['wrist']
                    if not j:
                        first = rgb.copy()
                        path = ROOT/f'first-{idx}.npz'
                        np.savez_compressed(path,rgb=first)
                        files.add(path)
                        correction,aligned = moves(bank,reader,rgb,z['table'][panel,pos,0,3])
                    np.testing.assert_array_equal(rgb,first)
                    with old.controller(correction[role]):
                        d = drop.j.play(study,w,rgb,0,'frozen')
                        drop.j.reissue(study,d)
                    proof = drop.j.s.base.verify(other,d['trial'],guard,audit)
                    path = ROOT/f'{idx}-{role}.json.gz'
                    files.add(path)
                    _write(path,dict(**d,amount=correction[role],method=role,proof=proof))
                    print(idx,role,round(correction[role],4),d['trial']['score'],d['trial']['reason'],
                          round(process_time()-start,1),flush=True)
            np.testing.assert_array_equal(original,table_commands(bank,z['images'][panel,:,0]))
            for k,v in banks(z,panel,pos).items():
                np.testing.assert_array_equal(v,bank[k])
            rows.append(dict(index=idx,aligned=aligned,table=original.tolist()))
    _write(ROOT/f'run-{slot}.json',dict(cpu=process_time()-start,rows=rows,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
