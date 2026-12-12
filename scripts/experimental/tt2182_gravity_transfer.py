"""Fresh wrist-only physics with paired height control and table revisits."""
from contextlib import contextmanager
from dataclasses import asdict,replace
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2181_wrist_gravity as G
from .tt4_transfer_trial import _read,_write,_hash

E,M,A = G.E,G.M,G.H.R.A
ROOT = Path('artifacts/tt2182_gravity_transfer')
PLAN = ROOT/'protocol.json'
PROFILES = dict(
    AA=replace(E.PROFILES['X'],gravity=.86,mass=1.19,gain=.84,drag=1.25,bearing_deg=102.,mean_mps=.58),
    AB=replace(E.PROFILES['W'],gravity=1.14,mass=.91,gain=.96,drag=.81,bearing_deg=217.,mean_mps=.61),
    AC=replace(E.PROFILES['V'],gravity=.90,mass=1.12,friction=.76,drag=1.14,bearing_deg=47.,mean_mps=.64),
    AD=replace(E.PROFILES['Y'],gravity=1.11,mass=.81,gain=1.07,damping=.89,bearing_deg=287.,mean_mps=.67))
JOBS = list(zip(range(2182121201,2182121205),PROFILES,strict=True))
base = M.player


def design():
    ROOT.mkdir()
    p = _read(E.PLAN)
    files = [Path(m.__file__) for m in (E,M,A,G,G.B,G.H)]
    files += [Path(__file__),E.PLAN,G.PLAN,G.ROOT/'summary.json',A.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(p,physics={k:asdict(v) for k,v in PROFILES.items()},jobs=JOBS,
        method='Four newly assigned wrist-only releases in four unseen physics '
        'combinations. Begin with the table encoder and wrist optical response. '
        'All roles learn height response and drift. Carry additionally estimates '
        'gravity after wrist reversals and keeps gravity and response across '
        'the four releases with TT2060 hybrid table revisits. Reset estimates '
        'gravity but starts each release from the table state. Static resets '
        'and holds only gravity fixed. Same rig, caps and public replay checks. '
        'No bounce fit before the first release. Historical table revisits only.',
        gate='Require table retention and ten uninterrupted verified flights on '
        'at least three of four in carry. Credit gravity only for an additional '
        'ten-flight run without fewer capped drops in reset vs static. '
        'Credit cross-release carry for more ten-flight runs AND lower first '
        'rise error vs reset. Report first drops and all termination reasons.'))


def player(nominal,limits,lens,role):
    actor = base(nominal,limits,lens,'static')
    if role=='static':
        M.adapt(actor.bounce)
    else:
        assert role=='motor'
        G.install(actor.bounce)
    return actor


@contextmanager
def study():
    with patch.multiple(E,ROOT=ROOT,PLAN=PLAN,PROFILES=PROFILES,JOBS=JOBS),patch.object(M,'player',player):
        yield


def run(role):
    with study():
        E.run(role,E.ROLES.index(role))


def report():
    with study():
        s = A.report()
    for role,run in s['runs'].items():
        run['capped'] = sum(r['reason'] is None for r in run['rows'])
        for r in run['rows']:
            d = _read(ROOT/f"{r['key']}-{role}.json.gz")
            r['g'] = d['changed']['bounce']['g']
            r['g_error'] = abs(r['g']-9.81*d['trial']['physics']['gravity'])
            r['all_awards'] = d['trial']['score']
            if role=='static':
                assert r['g']==9.81
                other = _read(ROOT/f"{r['key']}-reset.json.gz")
                first = next(e['step'] for e in d['trial']['events'] if e['kind']=='contact')
                assert other['trial']['actions'][:first]==d['trial']['actions'][:first]
    a,b,c = (s['runs'][r] for r in E.ROLES)
    s.update(passed=s['retained'] and a['ten']>=3,gravity=b['ten']>c['ten'] and b['capped']>=c['capped'])
    return s


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['runs'],s['passed'],s['gravity'],s['benefit'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
