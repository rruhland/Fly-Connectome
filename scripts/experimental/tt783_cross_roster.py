"""Carry TT775 timing memory across rosters with verified native trajectory caching."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt775_audit as A
from .tt4_transfer_trial import _read,_write,_hash

C = A.C
P,T,S,G = C.P,C.T,C.S,C.G
ROOT = Path('artifacts/tt783_cross_roster')
PLAN = ROOT/'protocol.json'
ROLES = ('transfer','scratch','reset','gated')
SEED = C.path('carry',23)


def base(i):
    return P.ROOT/f'frozen-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = C.ROOT/'summary.json'
    r = _read(src)
    assert r['advance'] and _hash(SEED)==r['results']['carry']['files'][-1]
    earlier = P.ROOT/'summary.json'
    z = _read(earlier)['results']['frozen']
    files = [Path(f.__file__) for f in (C,A,P,G,T,G.L,G.L.D,C.H)]
    files.extend([Path(__file__),src,C.PLAN,P.PLAN,earlier,SEED,G.L.D.BANK,P.H.MODEL])
    costs = []
    for i,h in enumerate(z['files']):
        assert _hash(base(i))==h
        files.append(base(i))
        g = _read(base(i))
        slow = any(G.L.trigger(w['ticks'][6]['x']) for p in g['points'] for w in p['windows'])
        costs.append(g['returns']+10 if slow else 1)
    _write(PLAN,dict(deck=_read(P.PLAN)['deck'],costs=costs,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT595 closing roster after TT775 carry on TT615. TT775 and TT754 '
        'scores seen, also inspected possible switches with final clock. Transfer continues '
        'from actual end memory. Scratch starts empty and carries. Reset starts empty each '
        'game. Gated fixed TT768. All chronological complete games. Speculatively fill a '
        'cache with complete native games using prior transfer memory, reset and fixed on '
        'each start. Accept a trajectory only on exact reconstruction of every active '
        'command, same slow activation and exact stream. No speculative updates enter real '
        'memory. No game identifiers or role-dependent information in sensor features. '
        'All preexisting historical assignments used for development. No fresh score.',
        gate='First 12 all arms. Extend to all 24 if transfer meets or beats TT754 on median '
        'and total without extra zeros and >=99% physical answers. Report actual vs scratch, '
        'reset, fixed, first differing awards and timing accuracy before each update. Require '
        'higher median and total than scratch plus a first-difference gain for cross-roster '
        'play transfer and lower common first-five timing MAE. Separate skill retention.'))


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def memory(role,state=None):
    if state is None and role=='transfer':
        state = _read(SEED)['end']
    return C.Memory('gated' if role=='gated' else 'carry',state)


def native(i,deck,m,mem):
    z = dict(protocol=_hash(PLAN),index=i,returns=0,points=[],complete=False,start=mem.state())
    while not z['complete']:
        j = len(z['points'])
        card,shot = S.match.serve(deck,i,j)
        pt = T.point(card,shot,j,z['returns'],m,mem)
        assert pt['reason']!='timeout'
        z['points'].append(pt)
        z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'])
        S.match.verify_stream(z,deck,i)
    z.update(end=mem.state())
    return z


def origin(z):
    f = Path(z['origin'])
    assert _hash(f)==z['source']
    old = _read(f)
    assert old['index']==z['index'] and old['complete'] and old['returns']==z['returns']
    return old


def play(role,i,deck,m,initial,cache):
    start = process_time()
    tag = 'pilot-'+role if cache else role
    f = path(tag,i)
    if f.exists():
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['start']==initial.state() and z['complete']
        origin(z)
        return memory(role,z['end'])
    z = dict(protocol=_hash(PLAN),role=tag,index=i,start=initial.state(),complete=True)
    pool = [base(i),*sorted(ROOT.glob(f'native-*-{i:02}.json.gz'))]
    for candidate in pool:
        g = _read(candidate)
        result = C.verify(g,m,initial)
        if result is not None:
            mem,trace = result
            break
    else:
        mem = memory(role,z['start'])
        g = native(i,deck,m,mem)
        validate,trace = C.verify(g,m,initial,True)
        assert validate.state()==mem.state()
        candidate = path('native-'+tag,i)
        g.update(owner=tag)
        _write(candidate,g)
    count = S.match.verify_stream(g,deck,i)
    assert g['complete'] and g['index']==i and count==g['returns']
    z.update(end=mem.state(),returns=count,trace=trace,origin=str(candidate),
             source=_hash(candidate),cpu=process_time()-start)
    _write(f,z)
    print(tag,i,count,candidate.name,round(z['cpu'],2),flush=True)
    return mem


def run(task,n):
    p = T.check()
    assert n in (12,24)
    if n==24:
        assert _read(ROOT/'first.json')['extend']
    m = G.L.D.Field()
    slot = int(task) if task.isdigit() else ROLES.index(task)
    S.C.worker([slot])
    S.M.WORLD[0][0].max_steps = 1000000
    if task.isdigit():
        order = sorted(range(n-12,n),key=lambda i:-p['costs'][i])
        for i in order[slot::4]:
            for role in ('transfer','reset','gated'):
                play(role,i,p['deck'],m,memory(role),True)
    else:
        mem = memory(task)
        for i in range(n):
            if task=='reset':
                mem = memory(task)
            mem = play(task,i,p['deck'],m,mem,False)


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Player=G.Player,Memory=C.Memory)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with P.M.context(),P.C.context(),context(),patch.object(G,'Movement',C.Motion):
            run(sys.argv[1],int(sys.argv[2]))
