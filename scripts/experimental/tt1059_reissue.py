"""Apply TT1058 independent command and clearance replay to the shared learned camera."""
from pathlib import Path
from unittest.mock import patch

from . import tt1059_shared_calibration as shared, tt1058_mount_audit as audit
from . import tt1091_simultaneous_contact as overlap
from .tt4_transfer_trial import _read, _write, _hash

ROOT = shared.ROOT
B, C, W = audit.B, audit.C, audit.W


def run():
    f = ROOT/'runs.json.gz'
    assert _hash(f)==_read(ROOT/'summary.json')['runs']
    records = _read(f)['runs']
    ready = _read(C.S.C.NEAR.source.PLAN)['ready']
    with (audit.pilot.grip.longer_neck(),patch.object(B.board,'drawing',B.drawing),
          B.board.builder(B.both.SPEC), C.S.C.speed.fast_court(), W.court(ready) as (a,cad),
          patch.object(C.S.M.C.core,'draw',C.source.E.W.A.DRAW)):
        _, hardware = B.both.hardware(a)
        assert hardware==_read(audit.pilot.ROOT/'summary.json')['hardware']
        module = audit.verify.local.BoxModule(a)
        court = audit.Court(cad.model)
        guard = audit.drops.audit_cad()
        checks = {}
        for mode, data in records.items():
            terminal = []
            class ContactAudit(overlap.Simultaneous):
                def check(self,tape):
                    proof = super().check(tape)
                    if 'simultaneous' in proof:
                        terminal.append(proof['simultaneous'])
                    return proof
            with patch.object(audit.drops,'Audit',ContactAudit):
                result = audit.check_drop(data['drop']['trial'],guard)
            result['unpaid_terminal_contacts'] = terminal
            print(mode, 'drops',len(result['verified']),result['gap'],flush=True)
            tt = []
            for row in data['tt']:
                court.gap = .025
                with C.S.C.NEAR.local.partner.enabled([]):
                    stats = audit.verify.replay(a,court,module,row)
                assert court.gap>0
                tt.append(dict(stats,gap=court.gap))
                print(mode, row['index'],stats['score'],court.gap,flush=True)
            checks[mode]=dict(tt=tt,drop=result)
        _write(ROOT/'replay.json',dict(script=_hash(Path(__file__)),runs=_hash(f),checks=checks))


if __name__=='__main__':
    run()
