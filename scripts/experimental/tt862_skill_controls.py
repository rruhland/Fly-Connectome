"""Decompose live movement selection on the TT859 course."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt859_renewed_competence as U
from .tt4_transfer_trial import _read,_write,_hash

B,M,W,A = U.B,U.M,U.W,U.A
ROOT = Path('artifacts/tt862_skill_controls')
PLAN = ROOT/'protocol.json'
ROLES = ('wins','mistakes','imitate')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(U.PLAN)
    files = [Path(v.__file__) for v in (B,M,W,A,U)]+[Path(__file__),U.PLAN,U.ROOT/'summary.json']
    files += [U.ROOT/f'{r}-{i:02}.json.gz' for r in U.ROLES for i in range(18)]
    assert _read(U.ROOT/'summary.json')['advance']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(roles=ROLES,design='Full historical TT859 again using the TT827 one-sided '
        'outcome controls on prior and all current routing data. The third '
        'condition always picks the nine-example wing movement on eligible '
        'left strokes. All receive full timing credit. Assess sensitivity to '
        'a single long point for TT859 carry versus every comparator. No '
        'selection changes and no fresh claims.',
        gate='For two-sided routing credit require carry above both one-sided '
        'conditions and above imitation on total. Test whether this remains '
        'true on removal of any single paired point. Report first divergence '
        'and first nine. Treat gains confined to one point as inconclusive.')
    _write(PLAN,p)


def report():
    p = M.check()
    m = U.V.M.Motor()
    m.wing = W.Wing(m)
    with M.context():
        data = {k:A.audit(k,p,m) for k in ROLES}
    s = {k:v[0] for k,v in data.items()}
    old = _read(U.ROOT/'summary.json')['results']
    for k,r in old.items():
        points = []
        for i,h in enumerate(r['files']):
            f = U.ROOT/f'{k}-{i:02}.json.gz'
            assert h==_hash(f)
            points.append(_read(f)['point'])
        data[k] = r,points
    paired = {}
    for k,(v,points) in data.items():
        if k=='carry':
            continue
        d = [a-b for a,b in zip(old['carry']['scores'],v['scores'],strict=True)]
        paired[k] = dict(A.compare(data['carry'][1],points),net=sum(d),minimum=sum(d)-max(d),
                         won=sum(y>0 for y in d),lost=sum(y<0 for y in d))
        print(k,v['total'],v['first'],v['coverage']['answered'],sum(d),sum(d)-max(d),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,paired=paired,
        benefit=all(paired[k]['net']>0 for k in ROLES),
        robust=all(paired[k]['minimum']>0 for k in ROLES)))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,ROLES=('wins','unused','mistakes','imitate'),
                             Memory=B.Memory,initial=B.initial),
              patch.object(M.J.D,'Motor',U.V.M.Motor)):
            report() if cmd=='report' else M.run(ROLES[int(cmd)])
