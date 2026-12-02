"""Replay a decisive TT282 transition with the original opponent and separate CAD."""
from time import process_time
from unittest.mock import patch

from . import tt282_delayed_wing_choices as test, tt37_joint_report as proof
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

OUT = test.ROOT / 'native-witness.json'


def run():
    p=test.checked()
    roles=('incumbent','mixed')
    files=[test.ROOT/(k+'.json.gz') for k in roles]
    docs=list(map(_read,files))
    n=test.N_PAIR
    if not all(len(d['rows'])>=n for d in docs):
        raise ValueError('Wait for assigned paired screen')
    pairs=[]
    for j,c in enumerate(p['paired']['assessment']):
        a,b=[d['rows'][j] for d in docs]
        features=[r['tt282']['public_outcome'] for r in (a,b)]
        if (not all(q['first_far'] for q in features) or test.BASE.incoming(a)!=test.BASE.incoming(b)
                or test.BASE.first_diff(a,b) is None):
            continue
        gains=[int(q['first_own'])+int(q['next_own'] is True) for q in features]
        if gains[0] != gains[1]:
            pairs.append((abs(gains[1]-gains[0]),j,c))
    if not pairs:
        _write(OUT,dict(protocol=_hash(test.PLAN),report='No changed pair with different scores on an exact first arrival'))
        return
    _,index,card=max(pairs,key=lambda x:(x[0],-x[1]))
    rows=[]
    for role,d in zip(roles,docs,strict=True):
        r=d['rows'][index]
        start=process_time()
        with patch.object(proof,'arena',test.FAR.arena):
            s=proof.replay_case(d['ready'],'random',card,r)
        if s['event_sha256']!=r['tt243']['event_sha256'] or s['clearance']['penetration_samples']:
            raise ValueError('Action-only CAD witness did not reproduce the native point')
        rows.append(dict(role=role,incoming=test.BASE.incoming(r),elapsed_cpu_s=process_time()-start,
                         next_sector=(r['placements']['delivered'][1]['selected_sector'] if len(r['placements']['delivered'])>1 else None),
                         **s))
    _write(OUT,dict(protocol=_hash(test.PLAN),case=card['id'],rows=rows,
                    selection='Largest absolute paired score change on the same exact first arrival, earlier in roster ties',
                    event_and_controls_source=[digest_json(d['rows'][index]['actions']) for d in docs]))


if __name__=='__main__':
    run()
