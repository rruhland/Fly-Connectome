"""Independent native replay of the camera-transfer commands with CAD checks."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import tt462_streak_witness as witness, tt93_clearance_parity as local
from . import tt1052_wrist_live as live
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

C = live.course
ROOT = Path('artifacts/tt1053_wrist_verify')


def replay(a, cad, module, r):
    pt = C.point(r['index'])
    a.launch(pt['shot'], card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    witness.guarded(a, cad)
    controls = np.array(r['actions'])
    assert np.max(abs(controls))<=.8 and np.max(abs(controls[:,5])) < 1e-10
    local_failures = []
    for t,(u, row) in enumerate(zip(controls, r['trace'], strict=True)):
        assert a.joints.tolist()==row['q']
        failures = module.at(a.joints.copy())
        if failures:
            local_failures.append([t, failures])
        _,_,end,cap,_ = a.exchange(u, witness.motor.MP.FAR_COMMAND)
        assert not cap and (not end or t+1==len(controls))
    assert end or r['capped']
    assert digest_json(a.events)==r['events']
    stats = witness.native_stats(a.events, truncated=not end)
    assert stats['near']==r['score']==sum(s==1 for _,s in r['awards'][1:])
    witness.verify_clearance(a)
    receipt = a.clearance_result()
    a._cad_reader = None
    terminal = witness.mujoco.MjData(cad.model)
    terminal.qpos[:] = a.data.qpos
    nearest = min((d for _,_,d in cad.distances(terminal,horizon=.025)), default=.025)
    minimum = min(nearest, receipt['nearest']['signed_m'])
    assert minimum>0 and not receipt['penetration_samples'] and not local_failures
    first = a.point_placements()['delivered'][0]
    opening = digest_json([first['far_contact'], first['near_bounce']])
    return dict(index=r['index'], role=r['role'], events=r['events'], score=r['score'],
                samples=receipt['samples']+1, controls=len(controls), minimum_m=minimum,
                opening=opening, local_failures=local_failures)


def run(roles):
    ROOT.mkdir(exist_ok=True)
    old = _read(C.board.MODEL)['winner']['spec']
    axes = np.array(old['axes']) @ Rotation.from_rotvec(C.TURN, degrees=True).as_matrix()
    ready = _read(C.S.C.NEAR.source.PLAN)['ready']
    with (C.board.builder(dict(old, axes=axes.tolist())), C.S.C.speed.fast_court(),
          witness.court(ready) as (a, cad), patch.object(C.S.M.C.core, 'draw', C.source.E.W.A.DRAW)):
        a.model.camera(C.WRIST_CAMERA).fovy[0] = C.FOV
        module = local.BoxModule(a)
        attachment = module.joints_retained()
        assert np.max(attachment)<.001
        for role in roles:
            src = live.ROOT/f'{role}.json.gz'
            d = _read(src)
            assert d['protocol']==_hash(live.PLAN)
            assert [r['index'] for r in d['records']]==_read(live.PLAN)['test']
            rows = []
            for r in d['records']:
                with C.S.C.NEAR.local.partner.enabled([]):
                    rows.append(replay(a, cad, module, r))
                print(role, r['index'], rows[-1]['score'], rows[-1]['minimum_m'], flush=True)
            _write(ROOT/f'{role}.json', dict(script=_hash(Path(__file__)), source=_hash(src),
                                             attachment_m=attachment, rows=rows))


def report():
    stats = _read(live.ROOT/'summary.json')['stats']
    rows, pins, matches = [], {}, []
    for role, v in stats.items():
        f = ROOT/f'{role}.json'
        d = _read(f)
        assert d['script']==_hash(Path(__file__))
        assert d['source']==v['sha256']==_hash(live.ROOT/f'{role}.json.gz')
        assert [r['score'] for r in d['rows']]==v['scores']
        pins[str(f)] = _hash(f)
        rows.extend(d['rows'])
    for i in _read(live.PLAN)['test']:
        x = [r['opening'] for r in rows if r['index']==i]
        matches.append(bool(x and len(set(x))==1))
    result = dict(protocol=_hash(live.PLAN), pins=pins, replays=len(rows),
                  samples=sum(r['samples'] for r in rows), controls=sum(r['controls'] for r in rows),
                  min_m=min(r['minimum_m'] for r in rows), matched_openings=matches)
    print(result)
    _write(ROOT/'summary.json', result)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('stage', choices=('run','report'))
    p.add_argument('--roles', nargs='+', choices=live.ROLES, default=live.ROLES)
    args = p.parse_args()
    run(args.roles) if args.stage=='run' else report()
