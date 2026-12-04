"""Replay known certified failures and protected games with the defensive option."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import tt463_archive_trial as earlier, tt467_defensive_reply as extra
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt467_defensive_reply');PLAN=ROOT/'protocol.json';OUT=ROOT/'physical.json.gz'
ENROLLED=(13845,10388,4078,4804,7940,11913,3665)
DEFICIT={13845,10388}


def check():
    source,cases=earlier.seal(); choose={c['id']:c for c in cases}
    prior=_read(earlier.RAW);archive={c['id']:c['runs'][-1] for c in prior['rows']}
    p=dict(schema=extra.PROFILE,pins={str(f):_hash(f) for f in
           (Path(__file__),Path(extra.__file__),Path(earlier.__file__),earlier.PLAN,earlier.RAW)},
           enrolment=[{k:choose[x][k] for k in ('id','tag','scope','card','shot')} for x in ENROLLED],
           gate='On the two previously known legally scored but physically unreturned shots after TT463, run the same actual '
                'settled near signed controls and compare native legal far answer with the already verified TT463 result. Do '
                'not claim a projected ball or a native contact alone as a score. Include unchanged genuine protected legal '
                'games, returned counterexamples and a no-feed. Fail closed if prior variation or legal credit changes on '
                'any protected game. No new or previously held evaluation files enter design.',
           mechanism='One contact-supported alternative after stock and expanded regular target search reject, preserving all '
                     'normal targets and any existing legal stroke. It searches a continuum of physical block/loft pace and '
                     'depth directions, but requires an actual isolated legal first bounce plus the unchanged full stock '
                     'timed finite-blade reach certificate. No direct impulse, changes in actuator force, or launch replacements.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists():
        if _read(PLAN)!=p:raise ValueError('Changed course, protected receipt or sealed defensive solver')
    else:_write(PLAN,p)
    return choose,archive


def run():
    find,archive=check();d=_read(OUT) if OUT.exists() else dict(plan=_hash(PLAN),rows=[])
    if d['plan']!=_hash(PLAN):raise ValueError('Different motor treatment in saved proof')
    for ident in ENROLLED[len(d['rows']):]:
        r=find[ident];old=archive[ident]
        adapter=SimpleNamespace(enabled=lambda log,**unused:extra.enabled(log))
        with earlier.world(r) as (a,q),patch.object(earlier,'next_',adapter):z=earlier.run_one(a,q,r,'extended')
        matched=digest_json([old['events'],old['placements']])==digest_json([z['events'],z['placements']]);
        actual_defenses=[t for t in z['checks'] if t['mode']==extra.PROFILE]
        gain=ident in DEFICIT and bool(z['matched_far_add'] and z['far']>old['far'] and z['near']==old['near'])
        d['rows'].append(dict(id=ident,kind='deficit' if ident in DEFICIT else 'protect',prior_native_far=old['far'],
                              new=z,unchanged=matched,genuine_gain=gain,defensive_attempts=actual_defenses));_write(OUT,d)
        print('TT467',ident,old['far'],z['far'],matched,gain,[(q['accepted'],q.get('native_contact_and_forward'),
             q.get('native_legal_outward_bounce'),q.get('certified_reachable')) for q in actual_defenses],flush=True)
    clear=lambda s:not s['penetration_samples'] and (s['terminal'] is None or s['terminal'][2]>=0.)
    final=dict(plan=_hash(PLAN),physical=_hash(OUT),gains=[r['id'] for r in d['rows'] if r['genuine_gain']],
            protected_unchanged={str(r['id']):r['unchanged'] for r in d['rows'] if r['kind']=='protect'},
            native_clear=bool(all(clear(r['new']['clearance']) for r in d['rows'])),
            cpu_s=sum(r['new']['process_cpu_s'] for r in d['rows']))
    final['possible_held_advance']=bool(final['gains'] and final['native_clear'] and all(final['protected_unchanged'].values()))
    _write(ROOT/'results.json',final);print('TT467 official',final,flush=True)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--seal',action='store_true');k=p.parse_args()
    (check if k.seal else run)()
