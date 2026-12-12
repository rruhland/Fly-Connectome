"""Native physics reissue and independent separation audit for TT1071."""
from pathlib import Path
from . import tt1071_unseen_switch as D,tt1063_bounce_replay as R
from .tt4_transfer_trial import _hash,_write,_read

ROOT = Path('artifacts/tt1073_transfer_witness')


def run():
    ROOT.mkdir(exist_ok=True)
    guard = R.audit_cad()
    results = []
    for view in D.C.VIEWS:
        for profile in D.P.CONFIRM:
            D.check(profile,view)
            path = D.path(profile,view)
            if not path.exists():
                continue
            f = ROOT/f'{profile}-{view}.json.gz'
            if not f.exists():
                a = R.replay(path,guard,rgb=False)
                _write(f,dict(replay=a,auditor=_hash(Path(R.__file__))))
            saved = _read(f)
            a = saved['replay']
            assert a['digest']==_hash(path) and saved['auditor']==_hash(Path(R.__file__))
            assert len(a['verified'])==a['score']
            r = dict(file=f.name,digest=_hash(f),score=a['score'],ticks=a['ticks'],
                     samples=a['samples'],nearest=a['nearest'],mount=a['blade_gripper_m'],
                     end=a['terminal'],rgb=a['rgb'])
            print(r,flush=True)
            results.append(r)
    if len(results)==4:
        _write(ROOT/'summary.json',dict(protocol=_hash(D.PLAN),script=_hash(Path(__file__)),rows=results))


if __name__=='__main__':
    run()
