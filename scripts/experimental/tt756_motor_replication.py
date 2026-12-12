"""Second historical panel for TT754's fixed bounded motor, with untruncated play."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

from . import tt710_drive_replication as Q, tt754_report as R
from .tt4_transfer_trial import _read,_write,_hash

P,T,S = R.P,R.T,R.M.A.S
ROOT = Path('artifacts/tt756_motor_replication')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    prior = Q.ROOT/'summary.json'
    scores = _read(prior)['results']['drive']
    assert _read(P.ROOT/'summary.json')['motor']
    paths = [Q.ROOT/f'drive-{i:02}.json.gz' for i in range(24)]
    assert [_hash(f) for f in paths]==scores['files']
    files = [Path(__file__),Path(R.__file__),Path(P.__file__),P.PLAN,P.ROOT/'summary.json',
             Q.PLAN,prior,*paths]
    _write(PLAN,dict(deck=_read(Q.PLAN)['deck'],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Native TT754 frozen motor, threshold 55 mm. Second (historical TT615) roster. '
        'Full 24, no substitutions. Compare TT710 and original TT553 after first shot identity, '
        'native credit and packet replay checks. Keep TT478 and raise non-scoring timeout to 1M. '
        'No online credit claim, no fresh evaluation.',
        gate='Replicate if both median and total exceed TT710 with fewer immediate failures. '
        'Report <=1 immediate separately. Split by assigned lateral vs compact.'))


def run(part):
    deck = T.check()['deck']
    S.C.worker([part])
    S.M.WORLD[0][0].max_steps = 1000000
    model = P.Motor()
    scores = _read(Q.ROOT/'summary.json')['results']['drive']['scores']
    for i in sorted(range(24),key=lambda i:-scores[i])[part::4]:
        mem = P.Memory('frozen')
        f = T.path('frozen',i)
        if f.exists():
            z = _read(f)
            assert z['complete'] and z['protocol']==_hash(PLAN)
            continue
        start = process_time()
        z = dict(protocol=_hash(PLAN),role='frozen',index=i,points=[],returns=0,
                 complete=False,start=mem.state(),source=_hash(Q.ROOT/f'drive-{i:02}.json.gz'),reused=0)
        while not z['complete']:
            j = len(z['points'])
            card,shot = S.match.serve(deck,i,j)
            pt = T.point(card,shot,j,z['returns'],model,mem)
            assert pt['reason']!='timeout'
            z['points'].append(pt)
            z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'],end=mem.state())
            S.match.verify_stream(z,deck,i)
        z['cpu'] = process_time()-start
        _write(f,z)
        print(part,i,z['returns'],round(z['cpu'],2),flush=True)


class Prior:
    def __truediv__(self,name):
        return Q.ROOT/name.replace('rolling-','drive-')


def report():
    p = T.check()
    old = _read(Q.ROOT/'summary.json')['results']
    model = P.Motor()
    with patch.object(R.A,'ROOT',Prior()),patch.object(P,'PLAN',PLAN):
        z = R.study(p,'frozen',24,model,old['drive'])
    r = {k:R.brief(v['scores']) for k,v in old.items()}
    r['frozen'] = z
    for k,v in r.items():
        labels = [c['exposure'] for c in p['deck']['assessment']]
        v['split'] = {a:R.brief([s for s,b in zip(v['scores'],labels) if a==b]) for a in sorted(set(labels))}
        print(k,v['scores'],v['median'],v['total'],v['split'],v.get('audit'),v.get('cpu'))
    ok = R.beats(z,r['drive']) and z['zeros']<r['drive']['zeros']
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=r,replicated=ok,opening=z['zeros']<=1))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with P.M.context(),P.C.context(),P.context(),patch.multiple(T,ROOT=ROOT,PLAN=PLAN):
            if cmd=='report':
                report()
            else:
                run(int(cmd))
