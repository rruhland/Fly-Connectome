"""Verify TT1057 trials on a second court, including jaw versus held blade."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1057_clear_fixture as pilot, tt1053_wrist_verify as verify
from . import tt1063_bounce_replay as drops
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_so101 import BLADE

ROOT = Path('artifacts/tt1058_mount_audit')
B = pilot.brace
C = B.both.C
W = verify.witness


class Court(W.CourtClearance):
    def __init__(self, model):
        super().__init__(model, articulated=True)
        self.gap = .025
        self.blade = model.geom(BLADE).id
        names = {B.board.GRIP_BODY,'learner_moving_jaw_so101_v1',
                 'learner_wrist_camera_mount',B.board.CAMERA_BODY}
        self.assembly = [i for i,j in enumerate(model.geom_bodyid)
                         if model.body(j).name in names and model.geom_group[i]!=3]
        assert self.assembly

    def distances(self, shadow, *, horizon):
        yield from super().distances(shadow, horizon=horizon)
        for j in self.assembly:
            self.gap = min(self.gap, W.mujoco.mj_geomDistance(
                self.model,shadow,self.blade,j,.025,None))


def check_drop(tape, guard):
    w = B.both.bounce.V.WristWorld(view=tape['view'],physics=tape['physics'])
    try:
        w.reset(tape['seed'])
        assert not any(t['inside'] for t in drops.shell_vertices(guard,w.arena))
        audit = drops.Audit(w.arena, guard)
        audit.geometry()
        with patch.object(w.arena,'_contacts',audit.watch):
            for i,u in enumerate(tape['actions']):
                if w.step(u):
                    assert i==len(tape['actions'])-1
        out = w.record()
        assert all(out[k]==tape[k] for k in tape.keys()-{'rgb_sha256','observed'})
        result = audit.check(tape)
        assert result['blade_gripper_m']>0
        return dict(samples=result['samples'], minimum_m=result['nearest'][2],
                    gap=result['blade_gripper_m'], verified=result['verified'])
    finally:
        w.close()


def run():
    ROOT.mkdir(exist_ok=True)
    f = pilot.ROOT/'runs.json.gz'
    assert _hash(f)==_read(pilot.ROOT/'summary.json')['runs']
    records = _read(f)['records']
    ready = _read(C.S.C.NEAR.source.PLAN)['ready']
    with (pilot.grip.longer_neck(),patch.object(B.board,'drawing',B.drawing),
          B.board.builder(B.both.SPEC), C.S.C.speed.fast_court(), W.court(ready) as (a,cad),
          patch.object(C.S.M.C.core,'draw',C.source.E.W.A.DRAW)):
        setup, hardware = B.both.hardware(a)
        assert hardware==_read(f)['hardware']
        module = verify.local.BoxModule(a)
        court = Court(cad.model)
        guard = drops.audit_cad()
        checks = {}
        for mode, data in records.items():
            result = check_drop(data['drop']['tape']['trial'],guard)
            print(mode, 'drops',len(result['verified']),result['gap'],flush=True)
            tt = []
            for row in data['tt']:
                court.gap = .025
                with C.S.C.NEAR.local.partner.enabled([]):
                    stats = verify.replay(a,court,module,row)
                assert court.gap>0
                tt.append(dict(stats,gap=court.gap))
                print(mode, row['index'],stats['score'],court.gap,flush=True)
            checks[mode]=dict(tt=tt,drop=result)
        _write(ROOT/'summary.json',dict(script=_hash(Path(__file__)),runs=_hash(f),checks=checks))


if __name__=='__main__':
    run()
