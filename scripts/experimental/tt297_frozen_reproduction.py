"""One exhaustive same-envelope native confirmation for two exact TT294 frozen banks."""

import argparse
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import re

import numpy as np

from . import tt287_ordinary_cell_learning as normal, tt294_earned_retention as retention
from . import tt278_fresh_cell_transfer as original
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical, load_rows

ROOT=Path('artifacts/tt297_frozen_reproduction')
PLAN=ROOT/'protocol.json'
COORDINATED=Path('artifacts/tt296_online_retention/allocation.json')
BANKS={r:retention.FILES[r] for r in ('coverage','fifo')}
EVALUATOR=('checked','resolved','evaluate','same_offers')
FEEDS=normal.FEEDS
CAP=240
SEED=297021226
EXPECTED=11


def manifest_files():
    """Include announced reserve and concurrent allocation ledgers."""
    label=re.compile(r'^tt([0-9]+)(?:_|$)')
    for folder in sorted(Path('artifacts').iterdir()):
        m=label.match(folder.name)
        if not m or not folder.is_dir() or int(m[1])>=297:
            continue
        for f in sorted(folder.rglob('*.json')):
            if ('protocol' in f.stem or f.stem.endswith('-plan') or
                f.name in ('allocation.json','next-reserve.json','design.json','plan.json')):
                yield f


def identity(release):
    return digest_json([v for k,v in sorted(release.items()) if k!='id'])


def candidate_pool():
    if not COORDINATED.is_file():
        raise ValueError('TT296 must lock its independent allocation before TT297')
    paired=_read(COORDINATED)
    if len(paired['assessment'])!=8:
        raise ValueError('Concurrent physical release assignment is not complete')
    d=normal.checked()
    pool_bound=np.asarray(d['measurement_bounds'])
    invariant=np.asarray(_read(original.PLAN)['measurement_limits'])
    if not np.array_equal(pool_bound,invariant) or not np.array_equal(pool_bound,paired['measurement_bounds']):
        raise ValueError('The earlier measurement envelope must remain exactly unchanged')
    histories={str(f):_hash(f) for f in manifest_files()}
    assert histories[str(COORDINATED)]==_hash(COORDINATED)
    recordings=measured_launches(FEEDS)
    original_denied=set(d['excluded_ids'])
    old_seeds=set()
    allocations=[]
    for f in histories:
        for a in original.records(_read(Path(f))):
            ident=a.get('id',a.get('release'))
            if ident in recordings:
                original_denied.add(ident)
            old_seeds.update(a[k] for k in ('seed','reply_seed') if isinstance(a.get(k),int))
    for c in paired['assessment']:
        i=c['id']; h=identity(recordings[i])
        if paired['allocated_measurement_sha256'][str(i)] != h:
            raise ValueError('Changed concurrent TT296 measured vector')
        allocations.append(dict(id=i,measurement_sha256=h,seed=c['seed'],reply_seed=c['reply_seed']))
    denied={identity(recordings[i]) for i in original_denied if i in recordings}
    seen=denied.copy()
    lo,hi=pool_bound
    candidates={}
    for i,row in sorted(recordings.items()):
        coords=np.asarray([row[k] for k in original.KEYS])
        f=identity(row)
        if i not in original_denied and f not in seen and np.all((coords>lo)&(coords<hi)):
            candidates[i]=f
            seen.add(f)
    return candidates,histories,old_seeds,original_denied,pool_bound,allocations


def seal():
    if PLAN.exists():
        return checked()
    prior=retention.checked()
    pool,hist,old_seeds,denied,bounds,coord=candidate_pool()
    if len(pool)!=EXPECTED:
        raise ValueError(f'Expected exactly {EXPECTED} previously unassigned physical vectors, observed {len(pool)}')
    rng=np.random.default_rng(SEED)
    def seed():
        while (k:=int(rng.integers(1,2**30))) in old_seeds:
            continue
        old_seeds.add(k)
        return k
    cards=[dict(card(int(i),'full',j,seed()),profile='reach',opening='random',reply_seed=seed())
           for j,i in enumerate(rng.permutation(sorted(pool)))]
    for role,file in BANKS.items():
        if _read(file)['checkpoint_sha256']!=_hash(normal.weights(file)) or len(load_rows(file))!=retention.ROWS:
            raise ValueError(f'Wrong exact frozen bank: {role}')
    if CAP!=normal.CAP or CAP<201:
        raise ValueError('Keep normal cap with ≥100 possible near returns')
    pins=(*BANKS.values(),*[normal.weights(f) for f in BANKS.values()],retention.PLAN,retention.HISTORY,
          retention.ROOT/'bank-selections.json',COORDINATED,normal.PLAN,original.PLAN,FEEDS,
          normal.opponent.ATLAS,normal.opponent.ROUTES,*normal.opponent.OFFER_SOURCES,
          Path(normal.opponent.__file__),Path(normal.active.__file__),Path(__file__))
    out=dict(schema='tt297-exhaustive-same-envelope-confirmation-v1',assessment=cards,cap=CAP,seed=SEED,
             roles=list(BANKS),bank_source={r:str(f) for r,f in BANKS.items()},inclusive_all_eligible=len(pool),
             exact_assigned_measurements={str(k):pool[k] for k in sorted(pool)},measurement_bounds=bounds.tolist(),
             measurement_fields=list(original.KEYS),historical_assignment_sha256=hist,amount_excluded=len(denied),
             concurrent=coord,inputs={str(f):_hash(f) for f in pins},
             evaluator={k:sha256(getsource(getattr(normal,k)).encode()).hexdigest() for k in EVALUATOR},
             earlier_tt294_count=len(prior['assessment']),
             design='There were only eleven distinct previously unassigned physical recordings remaining in '
                    'the earlier TT278/287/294 measured envelope after disjoint TT296 allocation. Test all '
                    'eleven, in permuted order with newly assigned opening and reply streams on both of the '
                    'exact TT294 768-row frozen banks. Uniform ordinary unstratified TT273 portfolios. No '
                    'entrance or outcome screening, substitutions, enlarged envelope, new weights or '
                    'mid-game training. Stop each of all eleven points only at the ordinary native terminal '
                    'or original 240-alternation limit. Benchmark tails include 5, 15, 30, 100 named own '
                    'returns. No far or near failure excluded. Save complete action/event proofs and shot '
                    'variation; every point attaining 100 receives a distinct native replay and movie.')
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,out)
    print('TT297 seal', [k['id'] for k in cards], 'count',len(pool),flush=True)
    return out


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
        raise ValueError('A sealed basis for the frozen replay changed')
    if any(sha256(getsource(getattr(normal,k)).encode()).hexdigest()!=h for k,h in p['evaluator'].items()):
        raise ValueError('Ordinary physical evaluation API changed')
    return p


def tape(role):
    return ROOT/(role+'.json.gz')


def validate(role,complete=True):
    p=checked()
    data=_read(tape(role))
    src=BANKS[role]; digest=_read(src)['rows'][-1]['memory']['after']
    if (data['cards']!=p['assessment'] or (complete and len(data['rows'])!=p['inclusive_all_eligible']) or
            data['carry_sha256']!=_hash(src) or data['plan_sha256']!=_hash(PLAN) or data['cap']!=p['cap']
            or data['mode']!='frozen' or any(r['memory']['before']!=digest or r['memory']['after']!=digest for r in data['rows'])):
        raise ValueError(f'Wrong or non-frozen whole-point {role} stream')
    if complete:
        data2=load_rows(tape(role))
        if len(data2)!=retention.ROWS or not all(identical(x,y) for x,y in zip(data2,load_rows(src),strict=True)):
            raise ValueError('The frozen output bank differs from the exact archived entrance')
    return data


def run(role):
    p=seal()
    normal.evaluate(role='tt297_'+role,plan=PLAN,path=tape(role),source=BANKS[role],draw_count=len(p['assessment']))
    return validate(role)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal',*BANKS))
    role=parser.parse_args().stage
    seal() if role=='seal' else run(role)
