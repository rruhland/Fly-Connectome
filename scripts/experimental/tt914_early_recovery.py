"""Separate lost preparation time from teaching limits on the TT910 high errors."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt910_high_transfer as V, tt913_high_errors as X
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

L,H,S,P = V.U.L,V.H,V.S,V.P
ROOT = Path('artifacts/tt914_early_recovery')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(X.PLAN)
    files = [Path(__file__),Path(X.__file__),X.PLAN]
    missed = []
    for i in range(4):
        f = X.path(i)
        z = _read(f)
        assert z['protocol']==_hash(X.PLAN) and not z['replay']['legal']
        files.append(f)
        missed.append(i)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='TT913 could no longer pass after its first four trials. '
        'Compare coach takeover from the original onset on all seven '
        'assigned exposures. Hindsight diagnosis. Use signed native prefix, '
        'physical partner, public observations and award reissue. No early '
        'membership available in deployed play.',
        gate='Pursue earlier preparation with this coach only for >=3 '
        'additional wins vs TT913, including >=2 distinct early public '
        'slow high cues at control six on recovered flights. Otherwise '
        'stop and investigate why the partner and coach disagree on reach.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'lesson-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    records = []
    with S.C.speed.fast_court():
        L.C.mentor.worker([4],'teacher')
        a = S.M.WORLD[0][0]
        for i,r in enumerate(X.samples()):
            f = path(i)
            assert r['case']==p['cases'][i]
            if not f.exists():
                now = process_time()
                def read(g):
                    if str(g)==r['case']['origin']:
                        return dict(points=[_read(g)['point']])
                    return _read(g)
                with (patch.object(L.T,'_read',read),patch.object(P,'family',H.family),S.C.NEAR.local.partner.enabled([]),
                      P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                    z = L.T.play(dict(r,case=dict(r['case'],point=0)))
                    z['case'] = r['case']
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-now,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==r['case']
            assert z['history'][:15]==r['history'][:15]
            assert z['replay']['commands']==digest_json(z['tape'])
            records.append(z)
            print(i,z['case']['id'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    starts = sorted({z['case']['id'] for z in records if z['replay']['legal']})
    s = L.T.stats(records)
    from time import sleep
    while not (X.ROOT/'summary.json').exists():
        sleep(3)
    later = _read(X.ROOT/'summary.json')
    new = sorted(set(starts)-set(later['starts']))
    early = [r['case']['id'] for r in X.samples() if r['case']['id'] in new and L.high(r['history'][20]['x'])]
    ok = len(starts)>=len(later['starts'])+3 and len(early)>=2
    print(s,starts,new,early,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,starts=starts,
        new=new,early=early,late=_hash(X.ROOT/'summary.json'),
        cpu=sum(z['cpu'] for z in records),files=[_hash(path(i)) for i in range(len(records))],advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
