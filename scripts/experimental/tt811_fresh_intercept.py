"""Preassigned fresh streaks after TT806, with earlier experience carried across starts."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from time import sleep
import sys
import numpy as np
from . import tt806_resume as Q, tt786_audit as A
from .tt4_transfer_trial import _read,_write,_hash

D,F = Q.D,A.M
C,G,T,S = F.C,F.G,F.T,F.S
ROOT = Path('artifacts/tt811_fresh_intercept')
PLAN = ROOT/'protocol.json'
SEED = 811120072
N = 24
ROLES = (*F.ROLES,'prior')
WARM = D.ROOT/'TT786-23.json.gz'
base_memory = F.memory
base_path = F.path


def allocate():
    alloc = F.F.A.roster
    scan = alloc.S.C.NEAR.source.G
    original = scan.manifests
    def expanded(before):
        files = set(original(before=811))
        for folder in ROOT.parent.glob('tt[45678][0-9][0-9]_*'):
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
    src = D.ROOT/'summary.json'
    s = _read(src)
    assert s['advance'] and s['results']['TT786']['files'][-1]==_hash(WARM)
    start = _read(WARM)['end']
    assert start['n']==[72,2623] and start['n']==s['results']['TT786']['end']
    assert _read(D.ROOT/'fallback.json')['report']==_hash(src)
    files = [Path(m.__file__) for m in (D,Q,D.N,D.N.K,D.N.R,D.M,F,A,C,G,T,T.game,
             G.L,G.L.D,C.H,T.A,T.A.roster,S.match,S.C.NEAR.local.partner,F.P.H,F.P.G.B,F.P.M.F)]
    files += [Path(__file__),Path(__file__).with_name('tt811_audit.py'),src,D.ROOT/'fallback.json',
              WARM,D.PLAN,F.PLAN,F.ROOT/'summary.json',D.N.PLAN,G.L.D.BANK,F.P.H.MODEL,F.P.G.B.BANK,
              F.P.M.F.MODEL,*[D.ROOT/f'TT786-{i:02}.json.gz' for i in range(N)]]
    p = _read(F.PLAN)
    assert _read(D.ROOT/'TT786-00.json.gz')['start']==p['start']
    deck,count = allocate()
    ids = [c['id'] for c in deck['assessment']]+deck['continuation_ids']
    assert len(set(ids))==len(set(deck['fingerprints'].values()))==N+16
    assert not set(p['deck']['fingerprints'].values()).intersection(deck['fingerprints'].values())
    assert all(v['exposure']==('compact' if j%2==0 else 'lateral') for j,v in enumerate(deck['assessment']))
    _write(PLAN,dict(seed=SEED,deck=deck,start=start,allocator_files=count,roles=ROLES,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        primary='TT806 fixed motor with TT775 online timing. Start after TT775 followed '
        'by TT783 transfer, followed by TT806 historical TT786. No double counting. '
        'After each public award learn lag from later inbound camera, weight four '
        'for a fault and one for success. No timing update for unobserved targets. '
        'Carry plays every point live at 60 Hz in assignment order through arm fault. '
        'Only public camera and encoders enter direct joint control. No teacher in play.',
        assignment='24 fresh measured launches, continuous physical TT478 responses. '
        'Alternate compact and lateral. Every legal arm return counts once, every '
        'opponent miss preserves the streak, subsequent serves score nothing. Require '
        'complete games. No replacement or selection by result, geometry or visibility.',
        gate='Primary median >=30 and <=1 zero. Report reply ratio targeting >=99%, '
        'geometry and coverage. Confirm qualifying result on larger independent roster. '
        'Independently check 100+ streak by native reissue and clearance.',
        controls='Same deck. Cold timing, reset each streak, locked warm, TT768 fixed '
        'trigger on same motor, original TT553 stock, original TT788 with same starting '
        'timing and updates. Only controls can reuse an earlier game with command, '
        'activation and full credit checks. TT553 always live. For play acceleration '
        'require higher median and total on first half than cold plus positive paired '
        'first-change net in that half. Compare timing separately.'))
    print('enrolled',count,len(ids),_hash(PLAN),flush=True)


def memory(role,p,state=None):
    return base_memory('carry' if role=='prior' else role,p,state)


def verify(g,m,mem,live=False):
    # Preserve missing optical reports as missing. No updates on such awards.
    if not any(c['eligibility'] is None for p in g['points'] for c in p['credit']):
        return Q.verify_original(g,m,mem,live)
    clone = C.Memory(mem.role,mem.state())
    trace = []
    for j,pt in enumerate(g['points']):
        for k,(w,c,out) in enumerate(zip(pt['windows'],pt['credit'],C.rally_outcomes(pt['events']),strict=True)):
            assert w['t']==c['onset'] and out['reward']==float(c['legal'])
            digest = C.digest_json(clone.state())
            if live:
                assert w['memory']==digest
            prev = np.array(w['pre'][-1]['q'])
            move = C.Motion(m,clone)
            for t,v in enumerate(w['ticks']):
                q = np.array(v['q'])
                u = move.step(t,v['x'],q,prev,np.array(v['ref']),m.limits)
                if u.tolist()!=pt['actions'][w['t']+t]:
                    if live:
                        raise ValueError((j,k,t,'action mismatch'))
                    return None
                prev = q
            e = move.choice
            if live:
                assert e==c['eligibility']
            if bool((e or {}).get('slow'))!=bool((c['eligibility'] or {}).get('slow')):
                return None
            if e is None and len(w['ticks'])>10:
                x = w['ticks'][10]['x']
                assert x is None or x[4]>=-.85
            trace.append(dict(j=j,k=k,digest=digest,clock=e and e['clock'],legal=c['legal']))
            clone.update(e,c['legal'])
    return clone,trace


@contextmanager
def context(role='carry'):
    roles = ('carry','prior') if role=='prior' else ROLES
    cls = D.M.Motor if role=='prior' else D.Motor
    with (patch.multiple(F,ROOT=ROOT,PLAN=PLAN,SEED=SEED,N=N,ROLES=roles,memory=memory),
          F.context(),patch.object(C,'verify',verify),patch.object(G.L.D,'Field',cls),
          patch.object(A.R.geo,'study',Q.geometry)):
        yield


def run(role,slot,follow):
    assert role in ROLES and slot in range(4)
    worker = S.C.worker
    def ready(name,i):
        f = base_path(name,i)
        if follow and name=='carry' and role not in ('carry','stock'):
            while not f.exists():
                sleep(4)
        return f
    with context(role),patch.object(F,'path',ready),patch.object(S.C,'worker',lambda _:worker([slot])):
        F.run(role)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        run(sys.argv[1],int(sys.argv[2]),'follow' in sys.argv[3:])
