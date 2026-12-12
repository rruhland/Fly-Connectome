"""Repeat the seven-to-forty second divergence under unchanged geared dynamics."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1146_long_wrist as L
from .tt4_transfer_trial import _read,_write,_hash

J,B,H,D,W = L.J,L.B,L.H,L.D,L.W
ROOT = Path('artifacts/tt1147_geared_pairs')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(L.PLAN)
    files = [Path(__file__),Path(L.__file__),L.PLAN]
    for arm in ('carry','frozen'):
        f = L.ROOT/f'{arm}-geared.json.gz'
        a = L.ROOT/('audit-'+f.name)
        assert _read(a)['source']==_hash(f)
        assert _read(f)['censored']==(arm=='carry')
        files.extend((f,a))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(arms=['carry','frozen'],profiles=['geared'],seeds=D.SEEDS['geared'][3:7],cap=1200,
        method='Replicate TT1146 first wrist drop under the same geared '
        'model only. Selected after seeing one benefit at 839 controls. '
        'Four previously unused matched releases, 20 seconds each. Same '
        'arm, public control and camera estimates, no memory of any '
        'previous drop. Always complete all four pairs. Compare survival '
        'and restricted paired duration. No tiebreak from flight count.',
        gate='Seek at least two extra survivals and no loss in paired '
        'duration, with at least three online survivals. A gate pass '
        'warrants a larger assessment, not a general superiority claim.')
    _write(PLAN,p)


def run(arm,slot):
    p = _read(PLAN)
    assert arm in p['arms'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    cls = L.U.F.Face if arm=='carry' else L.K.Fixed
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hardware),B.board.builder(B.SPEC)):
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        w = D.make_world('geared',view='wrist')
        try:
            L.U.configure(w,venue)
            for i,seed in enumerate(p['seeds']):
                f = ROOT/f'{arm}-{i}.json.gz'
                if not f.exists():
                    m = cls(w.limits,W.CENTER,W.RISE)
                    z = J.L.C.C.B.play(w,m,seed,p['cap'])
                    _write(f,dict(z,protocol=_hash(PLAN),fit=_hash(J.FIT),arm=arm))
                z = _read(f)
                t = z['trial']
                assert t['seed']==seed and z['protocol']==_hash(PLAN) and z['fit']==_hash(J.FIT)
                J.D.inspect(z,w.limits,cls)
                proof = ROOT/('audit-'+f.name)
                if not proof.exists():
                    a = D.check_drop(t,guard)
                    _write(proof,dict(a,source=_hash(f)))
                assert _read(proof)['source']==_hash(f)
                print(arm,i,t['score'],t['ticks'],t['reason'],flush=True)
        finally:
            w.close()


def report():
    p = _read(PLAN)
    rows = []
    for i,seed in enumerate(p['seeds']):
        for arm in p['arms']:
            f = ROOT/f'{arm}-{i}.json.gz'
            z = _read(f)
            t = z['trial']
            proof = ROOT/('audit-'+f.name)
            a = _read(proof)
            assert z['protocol']==_hash(PLAN) and t['seed']==seed and not z['before']['trials']
            assert z['before']==_read(ROOT/f'carry-{i}.json.gz')['before']
            assert t['physics']==L.asdict(D.PROFILES['geared']) and t['view']=='wrist'
            assert a['source']==_hash(f) and len(a['verified'])==t['score']
            assert a['trace']==t['motor']['goals_and_force_sha256']
            rows.append(dict(i=i,arm=arm,source=_hash(f),audit=_hash(proof),
                score=t['score'],ticks=t['ticks'],gap=a['gap'],survived=z['censored'],
                updates=z['after']['trials']))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
