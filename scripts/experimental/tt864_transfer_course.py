"""Branch after the mixed revisit to measure left-skill reacquisition elsewhere."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt861_dual_retention as R
from .tt4_transfer_trial import _read,_write,_hash

U,M,W,A,X = R.U,R.M,R.W,R.U.A,R.X
ROOT = Path('artifacts/tt864_transfer_course')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','locked','cold','trio')
LAST = R.ROOT/'game-23.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    old = Path('artifacts/tt786_fresh_clock/protocol.json')
    deck = _read(old)['deck']
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][:12]]
    p = _read(U.PLAN)
    assert not {v['card']['id'] for v in cases}&{v['card']['id'] for v in p['cases']}
    s = _read(R.ROOT/'summary.json')
    assert s['retained'] and s['files'][-1]==_hash(LAST)
    state = _read(LAST)['end']
    files = [Path(m.__file__) for m in (A,R,M,U,W,X,X.M)]
    files += [Path(__file__),old,LAST,U.PLAN,R.PLAN,R.ROOT/'summary.json',U.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(start={k:v for k,v in state.items() if k!='lessons'},lessons=state['lessons'],
        cases=cases,roles=ROLES,counts=[len(state['lessons'])],
        design='Left practice on first 12 historical TT786 launches. Prior TT786 '
        'ordinary opponent experience, no TT821 course launch overlap. Use TT859 '
        'unchanged and continue after TT861. Everyone retains timing acquired '
        'through ordinary and mixed play, 148 faults and 4686 legal. Compare '
        'continued routing updates with frozen competence after TT861, cold '
        'reacquisition and base alone. Fixed left requests on all earned replies '
        'with normal fallback. Historical practice points, no qualification.',
        gate='For earlier knowledge require more total and first six than cold, '
        'above base total, no opening losses, >=.98 replies, positive total '
        'difference against cold after removing its single largest paired gain. '
        'Report locked and actual left cues separately. Stop after 12.')
    _write(PLAN,p)


def report():
    p = M.check()
    m = X.M.Motor()
    m.wing = W.Wing(m)
    with M.context():
        data = {k:A.audit(k,p,m) for k in ROLES}
    s = {k:v[0] for k,v in data.items()}
    paired = {}
    for k,r in s.items():
        r['first_six'] = sum(r['scores'][:6])
        del r['first']
        print(k,r['total'],r['median'],r['first_six'],r['left_paid'],r['left'],r['wing'],r['coverage']['answered'])
        if k!='carry':
            dif = [a-b for a,b in zip(s['carry']['scores'],r['scores'],strict=True)]
            paired[k] = dict(A.compare(data['carry'][1],data[k][1]),net=sum(dif),minimum=sum(dif)-max(dif))
    a = s['carry']
    ok = (a['first_six']>s['cold']['first_six'] and paired['cold']['minimum']>0 and
          a['total']>max(s[k]['total'] for k in ('cold','trio')) and not paired['trio']['opening_loss']
          and a['coverage']['reply_rate']>=.98)
    print(ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,paired=paired,transfer=ok))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,Memory=U.Memory),
              patch.object(M.J.D,'Motor',X.M.Motor)):
            report() if cmd=='report' else M.run(ROLES[int(cmd)])
