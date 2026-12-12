"""First-drop controls with sparse camera estimates and unknown physics."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt1093_sparse_return as H,tt1072_switch_controls as K
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1094_sparse_controls')
PLAN = ROOT/'protocol.json'
A,V,W,G,P,M = H.A,H.V,H.W,H.G,H.P,H.M
ROLES = ('carry','frozen','cold','original')


class Synced(H.Sparse):
    def adapt(self):
        # The camera velocity and the fitted position in this update were
        # observed at capture time, before the packet reached the controller.
        self.t -= self.age
        try:
            super().adapt()
        finally:
            self.t += self.age

    def update(self,x):
        g = self.g
        super().update(x)
        if not self.online:
            self.g = g


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    pins = p['pins']
    files = [Path(__file__),Path(H.__file__),Path(K.__file__),H.PLAN,H.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert sum(r['survived'] and r['role']=='sparse' for r in _read(H.ROOT/'summary.json')['rows'])>=4
    _write(PLAN,dict(pins=pins,profiles=P.CONFIRM,seeds=P.CONFIRM_SEEDS[7:11],roles=ROLES,
        cap=p['cap'],delay=p['delay'],period=p['period'],
        method='Four previously unused releases on each of two tested physics '
        'settings, cleared mount, wrist alone at 30 Hz with 33 ms delay. '
        'Keep TT1093 as original. Carry uses capture time for rebound speed '
        'adaptation as well as flight timing. Frozen holds all response '
        'parameters. Cold uses the same online rule and TT1072 nominal '
        'geometry, no TT-derived arm, lag or collision prior. Reset before '
        'every release, online learning within a drop only. No exposure '
        'to the profile. Count survival before number of bounces.',
        gate='Report all eight results per arm. Seek >=6/8 survival '
        'for corrected time handling and >=2 more than each control '
        'before crediting both learning and transfer. No selecting '
        'between original and corrected after seeing outcomes.'))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with G.longer_neck():
        guard = G.audit.audit_cad()
    for n,profile in enumerate(p['profiles']):
        with G.longer_neck():
            w = V.WristWorld(view='wrist',physics=A.asdict(P.PROFILES[profile]))
        try:
            for i,seed in enumerate(p['seeds']):
                if (i+n*len(p['seeds']))%3!=int(slot):
                    continue
                for role in ROLES:
                    f = ROOT/f'{profile}-{role}-{i}.json.gz'
                    with patch.object(M.T.A,'Arm',K.Nominal if role=='cold' else M.T.A.Arm), \
                            patch.object(M,'lag',(lambda *args:0.) if role=='cold' else M.lag):
                        cls = H.Sparse if role=='original' else Synced
                        m = cls(w.limits,W.CENTER,W.RISE,dict(cold='empty',frozen='frozen').get(role,'carry'))
                        if not f.exists():
                            z = A.episode(w,m,p,seed,'stamped')
                            z.update(profile=profile,role=role,protocol=_hash(PLAN))
                            _write(f,z)
                    z = _read(f)
                    assert z['protocol']==_hash(PLAN)
                    if role=='frozen':
                        assert z['before']==z['after']
                    t = z['trial']
                    print(profile,role,i,t['score'],t['ticks'],t['reason'],flush=True)
                    with patch.object(A,'ROOT',ROOT):
                        A.audit(f,guard)
        finally:
            w.close()


def report():
    with patch.multiple(A,ROOT=ROOT,PLAN=PLAN):
        A.report()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
