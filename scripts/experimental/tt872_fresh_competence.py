"""Prospective TT859 native evaluation with continued memory after TT861."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time,sleep
from unittest.mock import patch
import sys
from . import tt865_return_transfer as D, tt811_audit as Q
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,M,X,U,W,S = D.J,D.M,D.X,D.U,D.W,D.J.S
ROOT = Path('artifacts/tt872_fresh_competence')
PLAN = ROOT/'protocol.json'
SEED = 872121226
N = 24
ROLES = ('carry','locked','cold','reset','trio','prior','stock')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(D.ROOT/'summary.json')
    assert s['advance'] and s['protocol']==_hash(D.PLAN)
    initial = _read(D.LAST)['end']
    assert initial['n']==[148,4686] and len(initial['lessons'])==164
    files = [Path(m.__file__) for m in (D,D.R,U,X.M,X.W,X.W.L,W,M,J,J.F,J.D,J.C,J.G,J.T,
             J.T.game,J.F.X,J.S.match,J.T.A.roster,J.S.C.NEAR.local.partner,Q)]
    files += [Path(__file__),J.PLAN,D.LAST,D.PLAN,D.ROOT/'summary.json',D.R.PLAN,D.R.ROOT/'summary.json',
              U.PLAN,U.ROOT/'summary.json',W.PLAN,X.M.PLAN,X.W.PLAN,X.PLAN,J.F.P.H.MODEL,J.G.L.D.BANK,J.F.P.G.B.BANK]
    files.extend(W.C.path(i) for i in range(len(_read(W.C.PLAN)['cases'])))
    with patch.multiple(J,ROOT=ROOT,PLAN=PLAN,SEED=SEED,N=N):
        deck,count = J.allocate()
    ids = [c['id'] for c in deck['assessment']]+deck['continuation_ids']
    assert len(set(ids))==len(set(deck['fingerprints'].values()))==N+16
    for d in _read(D.PLAN)['decks']+_read(X.PLAN)['decks']:
        assert not set(deck['fingerprints'].values()).intersection(d['fingerprints'].values())
    assert all(c['exposure']==('compact' if i%2==0 else 'lateral') for i,c in enumerate(deck['assessment']))
    _write(PLAN,dict(seed=SEED,deck=deck,start=initial,allocator_files=count,roles=ROLES,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='New measured TT811 allocator starts, alternating compact and '
        'lateral TT478. Preserve every streak through actual arm failure. '
        'Opponent misses preserve count. Serves add zero. Carry starts at '
        'TT861 endpoint, trained routing and timing, TT848 plus TT822. '
        'Update both from public camera, body and actual awards. Earlier '
        'training examples available, no planner in play. All primary games '
        'live and sequential. No influence from concurrent historical runs.',
        controls='Freeze both memories, cold learn both from empty, reset both '
        'to empty each game, trio disables wing while learning timing, prior '
        'TT806 online on same starting timing, TT553 stock live. Other than '
        'stock, controls can reuse a game after matching all active commands '
        'and slow and wing decisions and regenerating all updates. Cold '
        'and reset use the same movement library. Measure first half score '
        'for cold vs carry. Report historical comparisons separately.',
        gate='Carry median >=30, at most one zero. Require complete streaks. '
        'Report opponent reply rate against 99% and actual workspace. '
        'A qualifying panel requires larger independent confirmation. '
        'Seek independent native reissue with CAD on a >=100 primary streak. '
        'TT478 retains its limited height range. Evaluate expanded reach separately.'))
    print('enrolled',count,len(ids),_hash(PLAN),flush=True)


class Memory(U.Memory):
    def update(self,e,legal):
        if self.role!='locked':
            super().update(e,legal)


def memory(role,state):
    if role=='prior':
        return J.F.Clock('carry',state)
    return Memory(role if role in ('locked','trio') else 'carry',state)


def initial(p,role):
    if role=='stock':
        return None
    if role=='prior':
        return {k:v for k,v in p['start'].items() if k!='lessons'}
    if role in ('cold','reset'):
        return dict(J.C.H.Clock('carry').state(),lessons=[])
    return p['start']


def motor(role):
    if role=='prior':
        return J.D.Motor()
    m = X.M.Motor()
    m.wing = W.Wing(m)
    return m


@contextmanager
def context(role):
    if role in ('stock','prior'):
        with J.context():
            yield
    else:
        with (patch.object(M,'Memory',Memory),M.context(),patch.object(S.M.C.core,'draw',W.A.DRAW)):
            yield


def verify(g,m,mem,live):
    # For a control, require identical routing in addition to the action and
    # slow-state checks. The prior has no route at any time.
    if live:
        return J.verify(g,m,mem,True)
    flags = iter(bool(((c['eligibility'] or {}).get('route') or {}).get('use'))
                 for pt in g['points'] for c in pt['credit'])
    original = J.C.Motion
    changes = []
    class Motion(original):
        def step(self,j,*args):
            u = super().step(j,*args)
            if j==0:
                used = bool((getattr(self,'route',None) or {}).get('use'))
                if used!=next(flags):
                    changes.append(True)
            return u
    with patch.object(J.C,'Motion',Motion):
        answer = J.verify(g,m,mem)
    if answer is not None and not changes:
        assert next(flags,None) is None
        return answer


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def load(role,i):
    f = path(role,i)
    z = _read(f)
    assert z['index']==i and z['role']==role and z['protocol']==_hash(PLAN)
    if not z['donor']:
        return z,z
    src = path(z['donor'],i)
    assert z['source']==_hash(src)
    g = _read(src)
    assert not g['donor'] and g['protocol']==_hash(PLAN) and g['returns']==z['returns']
    return z,g


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p


def write(f,z):
    tmp = f.with_name('saving-'+f.name)
    _write(tmp,z)
    tmp.replace(f)


def run(role,slot,follow):
    assert role in ROLES
    p = check()
    deck = p['deck']
    S.C.worker([slot])
    S.M.WORLD[0][0].max_steps = 1000000
    state = initial(p,role)
    with context(role):
        m = None if role=='stock' else motor(role)
        for i in range(N):
            if role=='reset':
                state = initial(p,role)
            f = path(role,i)
            if f.exists():
                z,g = load(role,i)
                assert z['start']==state and S.match.verify_stream(g,deck,i)==z['returns']
                state = z['end']
                continue
            if follow and role not in ('carry','stock'):
                while not path('carry',i).exists():
                    sleep(2)
            t = process_time()
            donor = None
            if role=='stock':
                g = J.F.stock(i,deck)
                trace,end = [],None
            else:
                mem = memory(role,state)
                for candidate in ROLES[:ROLES.index(role)]:
                    src = path(candidate,i)
                    if not src.exists():
                        continue
                    other = _read(src)
                    if other['donor']:
                        continue
                    assert other['protocol']==_hash(PLAN)
                    result = verify(other,m,mem,False)
                    if result is not None:
                        mem,trace = result
                        donor,g = candidate,other
                        break
                else:
                    g = J.F.X.native(i,deck,m,mem)
                    copy,trace = verify(g,m,memory(role,state),True)
                    assert copy.state()==mem.state()
                end = mem.state()
                if role=='locked':
                    assert state==end
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert S.match.verify_stream(g,deck,i)==g['returns']
            z = dict(index=i,returns=g['returns'],complete=True,source=_hash(src)) if donor else g
            z.update(protocol=_hash(PLAN),role=role,donor=donor,trace=trace,start=state,
                     end=end,cpu=process_time()-t)
            write(f,z)
            state = end
            print(role,i,z['returns'],donor,end and end['n'],round(z['cpu'],1),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        run(sys.argv[1],int(sys.argv[2]),'follow' in sys.argv[3:])
