"""Ablate the face target and within-drop learning on the TT1125 shared wrist."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1125_face_transfer as S
from .tt4_transfer_trial import _read,_write,_hash

J,P,F = S.J,S.P,S.F
ROOT = Path('artifacts/tt1135_face_controls')
PLAN = ROOT/'protocol.json'
ARMS = ('center','frozen')


class Fixed(F.Face):
    def __init__(self,limits,center,rise):
        super().__init__(limits,center,rise,'frozen')

    def step(self,x,q,ref):
        before = self.state()
        u = super().step(x,q,ref)
        assert self.state()==before and not self.online
        return u


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(S.PLAN)
    src = S.ROOT/'wrist'
    files = [Path(__file__),Path(S.__file__),S.PLAN]
    for profile in p['profiles']:
        for i,seed in enumerate(p['seeds']):
            f = src/f'{profile}-long-{i}.json.gz'
            a = src/('audit-'+f.name)
            z = _read(f)
            assert z['censored'] and z['trial']['seed']==seed
            assert _read(a)['source']==_hash(f)
            files.extend((f,a))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(views=['wrist'],controls=ARMS,
        method='Replay all eight TT1125 wrist releases. Center restores '
        'TT1095 with online estimates and no TT1114 aim change. Frozen '
        'uses the TT1114 aim and disables all within-drop parameter '
        'updates. Same observation rules, mechanics, registration, '
        'encoder feedback and table tennis starting priors. Physical '
        'and command verification. No additional seeds.',
        gate='For each contrast require two or more extra full survivals '
        'and no losses in either profile. Report all outcomes, avoid '
        'claiming that an effect of target placement is due to learning.')
    _write(PLAN,p)


def run(arm):
    assert arm in ARMS
    root = ROOT/arm
    root.mkdir(exist_ok=True)
    cls = Fixed if arm=='frozen' else J.D.Damped
    with (patch.multiple(J,ROOT=root,PLAN=PLAN,ROLES=('long',)),
          patch.multiple(P,ROOT=root,PLAN=PLAN),patch.object(J.D,'Damped',cls)):
        for profile in _read(PLAN)['profiles']:
            J.run(profile)
        J.report()


def report():
    p = _read(PLAN)
    rows = []
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for arm,root in [('aim',S.ROOT/'wrist')]+[(a,ROOT/a) for a in ARMS]:
        cls = dict(aim=F.Face,center=J.D.Damped,frozen=Fixed)[arm]
        with J.G.longer_neck():
            w = J.V.WristWorld(view='wrist')
        try:
            for profile in p['profiles']:
                for i,seed in enumerate(p['seeds']):
                    f = root/f'{profile}-long-{i}.json.gz'
                    z = _read(f)
                    a = _read(root/('audit-'+f.name))
                    assert a['source']==_hash(f) and len(a['verified'])==z['trial']['score']
                    assert z['trial']['seed']==seed and z['fit']==_hash(J.FIT)
                    assert z['before']==_read(S.ROOT/'wrist'/f.name)['before']
                    J.D.inspect(z,w.limits,cls)
                    rows.append(dict(arm=arm,profile=profile,i=i,digest=_hash(f),
                        score=z['trial']['score'],survived=z['censored'],gap=a['gap']))
        finally:
            w.close()
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
