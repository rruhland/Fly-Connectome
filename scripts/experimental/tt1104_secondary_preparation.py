"""Supplementary earlier mixed cohorts for the unchanged TT1102 observer."""
from pathlib import Path
from time import process_time
import sys

from . import tt1103_native_preparation as N
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1104_secondary_preparation')
PLAN = ROOT/'protocol.json'
SOURCES = [('tt919_combined_skills','combined'),('tt919_combined_skills','prior'),
           ('tt934_early_games','early'),('tt934_early_games','paired'),
           ('tt994_mixed_reflex','unusual'),('tt994_mixed_reflex','risk')]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(N.__file__),N.PLAN,N.ROOT/'summary.json',N.P.POLICY,
             Path(N.P.__file__),Path(N.Y.G.__file__)]
    primary = {pt['card']['id'] for f in _read(N.PLAN)['pins']
               if f.endswith('.json.gz') for pt in _read(Path(f))['points']}
    cases,skipped,seen = [],[],set(primary)
    for source,role in SOURCES:
        directory = ROOT.parent/source
        files.append(directory/f'{role}.json')
        hashes = _read(files[-1])['files']
        paths = sorted(directory.glob(f'{role}-*.json.gz'))
        for f,h in zip(paths,hashes,strict=True):
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(_read(f)['points']):
                idx = pt['card']['id']
                for k,w in enumerate(pt['windows']):
                    if N.P.E.target(w['ticks'][6]['x']):
                        case = dict(file=str(f),j=j,k=k,launch=idx,label=source,role=role)
                        if idx in seen:
                            skipped.append(dict(**case,primary=idx in primary))
                            continue
                        cases.append(case)
                        seen.add(idx)
    assert len(cases)==4
    _write(PLAN,dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files},
        cases=cases,skipped=skipped,
        method='After one native transfer gain in four TT1103 shots, collect limited '
        'extra historical evidence with the identical frozen movement. Earlier '
        'TT919 combined then prior and TT934 early then paired. Retain first '
        'optical trigger per distinct launch. Exclude all launch IDs assigned in '
        'any TT1103 roster, eliminating both additional TT994 roles. Four eligible '
        'additional launches known before grading. Use TT934 paired for TT919 '
        'combined with its early selector disabled and verify every prefix command. '
        'Require event digest and command replay. No pooling into the primary '
        'gate, changes to the model or claims about complete or fresh games.'))


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run():
    cfg = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in cfg['pins'].items())
    a = N.P.E.X.F._world(0)
    rows = []
    for i,case in enumerate(cfg['cases']):
        f = path(i)
        if not f.exists():
            assert case['role'] in ('early','combined','paired')
            start = process_time()
            m = N.Y.motor('early' if case['role']=='early' else 'paired')
            m.preparation = _read(N.P.POLICY)
            with N.Y.course(a),N.S.C.NEAR.local.partner.enabled([]):
                r = N.live(a,m,case)
            _write(f,dict(protocol=_hash(PLAN),case=case,cpu=process_time()-start,**r))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==case
        assert digest_json(z['tape'])==z['verified']['commands']
        rows.append(dict(**case,original=z['original'],new=z['verified']['legal'],
                         active=z['active'],changed=z['changed'],file_hash=_hash(f),cpu=z['cpu']))
        print(rows[-1],flush=True)
    s = dict(protocol=_hash(PLAN),rows=rows,cpu=sum(r['cpu'] for r in rows),
             gain=sum(r['new'] and not r['original'] for r in rows),
             loss=sum(not r['new'] and r['original'] for r in rows))
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
