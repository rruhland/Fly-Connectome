"""Prospective TT775 online panel, initialized after TT615 and TT595 in that order."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

from . import tt783_audit as R, tt615_fresh_transfer as F
from .tt4_transfer_trial import _read,_write,_hash

X,P,C,S,T = R.X,R.P,R.C,R.S,R.T
G = C.G
ROOT = Path('artifacts/tt786_fresh_clock')
PLAN = ROOT/'protocol.json'
SEED = 786120048
N = 24
WARM = X.path('transfer',23)
ROLES = ('carry','cold','reset','locked','gated','stock')


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def allocate():
    alloc = F.A.roster
    scan = alloc.S.C.NEAR.source.G
    original = scan.manifests
    def expanded(before):
        files = set(original(before=786))
        for folder in ROOT.parent.glob('tt[4567][0-9][0-9]_*'):
            if folder==ROOT:
                continue
            for pat in ('**/*protocol.json','*plan.json','*deck*.json','*allocation*.json',
                        '*starts.json','**/streak-*.json.gz','*enrollment.json'):
                files.update(folder.glob(pat))
        return sorted(files)
    with (patch.multiple(alloc,ROOT=ROOT,SEED=SEED,NEW={'panel':N}),
          patch.object(scan,'manifests',expanded)):
        decks,count = alloc.fresh_decks()
    return decks['panel'],count


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    with P.M.context(),P.C.context(),X.context(),patch.object(G,'Movement',C.Motion):
        stats,games = R.audit('transfer',24,G.L.D.Field(),T.check())
    assert stats['total']==921 and stats['median']==19 and stats['zeros']==0
    start = games[-1]['end']
    assert start['n']==[48,1628] and games[0]['start']==_read(X.SEED)['end']
    prior = _read(C.ROOT/'summary.json')
    assert prior['results']['carry']['files'][-1]==_hash(X.SEED)
    files = [Path(v.__file__) for v in (X,R,F,C,P,T,T.game,G,G.L,G.L.D,C.H,T.A,
             T.A.roster,S.match,S.C.NEAR.local.partner,P.H,P.L,P.G.B,P.M.F)]
    files += [Path(__file__),P.H.MODEL,G.L.D.BANK,P.G.B.BANK,P.M.F.MODEL,C.PLAN,X.PLAN,
              C.ROOT/'summary.json',X.SEED,*[X.path('transfer',i) for i in range(24)]]
    files.extend(Path(z['origin']) for z in games)
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    deck,count = allocate()
    ids = [c['id'] for c in deck['assessment']]+deck['continuation_ids']
    assert len(set(ids))==len(set(deck['fingerprints'].values()))==N+16
    assert all(v['exposure']==('compact','lateral')[j%2] for j,v in enumerate(deck['assessment']))
    _write(PLAN,dict(seed=SEED,deck=deck,start=start,pins=pins,allocator_files=count,roles=ROLES,
        primary='Carry alone qualifies. Start after TT775 then TT783, 48 complete games. '
        'TT775 clock and direct movements unchanged. Empty exploration. Fit lag on each '
        'actual award with weight 4 for a fault and 1 for a win. Use no privileged state '
        'or at-play planning. All primary actions issued live at 60 Hz from public camera '
        'and encoder observations. No trajectory reuse for the primary. No tuning.',
        assignment='All 24 preassigned measured releases in order with TT478 physically '
        'reactive continuous returns. Alternate compact and lateral, starting compact. '
        'Identical deck for all comparisons. Opponent misses preserve returns. Subsequent '
        'serves add none. Only an arm fault ends a game. Never replace a start or accept '
        'an unfinished or timed-out game. Report any failure. Separate longest single '
        'point from total streak and include coverage and opponent replies.',
        gate='Require median >=30, <=1 zero in first 24 before confirmation on a larger '
        'fresh roster, seek >=99% physical replies, separately verify 100+ under native '
        'signed reissue and articulated clearance. Report full scores, exposure splits, '
        'reply uncertainty by whole games. No optional exclusions or restricted area.',
        controls='Same motor cold with learning, reset timing each game, locked warm '
        'timing, TT768 fixed trigger and TT553 earlier controller. Reuse on non-primary '
        'roles only after checking the full stream and exact commands on every movement '
        'with the current memory. Rerun every disagreement live. Stock plays live. '
        'Compare total, median, zeros, first and last halves. For acceleration in play '
        'require higher first-half median and total than cold, positive net matched first '
        'rescues. Compare earlier timing errors separately on TT775 retained queries.'))
    print('enrolled',count,len(ids),_hash(PLAN),flush=True)


class Clock(C.Memory):
    def update(self,e,legal):
        if self.role!='locked':
            super().update(e,legal)


@contextmanager
def context():
    with (P.M.context(),P.C.context(),patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Player=G.Player,
          Memory=Clock),patch.object(C,'Memory',Clock),patch.object(G,'Movement',C.Motion),patch.object(X,'PLAN',PLAN)):
        yield


def memory(role,p,state=None):
    if state is None and role in ('carry','locked'):
        state = p['start']
    return Clock(role if role in ('gated','locked') else 'carry',state)


def stock(i,deck):
    g = dict(index=i,points=[],complete=False,returns=0)
    while not g['complete']:
        j = len(g['points'])
        card,shot = S.match.serve(deck,i,j)
        pt = T.game.episode(card,shot,j,g['returns'],T.game.Policy(None))
        assert pt['reason']!='timeout'
        g['points'].append(pt)
        g.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'])
        S.match.verify_stream(g,deck,i)
    return g


def resolve(role,i):
    f = path(role,i)
    z = _read(f)
    assert z['role']==role and z['index']==i and z['protocol']==_hash(PLAN) and z['complete']
    if z['donor']:
        assert role not in ('carry','stock') and ROLES.index(z['donor'])<ROLES.index(role)
        f = path(z['donor'],i)
        assert _hash(f)==z['source']
        g = _read(f)
        assert g['complete'] and not g['donor'] and g['index']==i and g['returns']==z['returns']
    else:
        g = z
    return f,g


def run(role):
    assert role in ROLES
    p = T.check()
    deck = p['deck']
    S.C.worker([ROLES.index(role)%4])
    S.M.WORLD[0][0].max_steps = 1000000
    m = G.L.D.Field()
    mem = memory(role,p)
    for i in range(N):
        if role=='reset':
            mem = memory(role,p)
        f = path(role,i)
        if f.exists():
            z = _read(f)
            _,g = resolve(role,i)
            assert z['start']==mem.state() and S.match.verify_stream(g,deck,i)==z['returns']
            mem = memory(role,p,z['end'])
            continue
        start = process_time()
        initial = mem.state()
        donor = None
        if role=='stock':
            g = stock(i,deck)
            trace = []
        else:
            for candidate in ROLES[:ROLES.index(role)]:
                src = path(candidate,i)
                if not src.exists() or _read(src)['donor']:
                    continue
                src,g = resolve(candidate,i)
                check = C.verify(g,m,mem)
                if check is not None:
                    mem,trace = check
                    donor = candidate
                    break
            else:
                g = X.native(i,deck,m,mem)
                restored,trace = C.verify(g,m,memory(role,p,initial),True)
                assert restored.state()==mem.state()
            if role in ('locked','gated'):
                assert initial==mem.state()
        assert S.match.verify_stream(g,deck,i)==g['returns']
        z = (dict(index=i,returns=g['returns'],complete=True,source=_hash(src)) if donor else g)
        z.update(protocol=_hash(PLAN),role=role,start=initial,donor=donor,trace=trace,end=mem.state(),
                 cpu=process_time()-start)
        _write(f,z)
        print(role,i,z['returns'],donor,mem.n,round(z['cpu'],1),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with context():
            run(sys.argv[1])
