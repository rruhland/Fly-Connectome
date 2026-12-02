"""Fit a protected public-context preference between the real transport controls."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt413_skill_transport as t
from .tt4_transfer_trial import _hash,_read,_write


def exit_state(r):
    offers={q['leg']:q for q in r['placements']['delivered']};a=offers.get(0)
    if a is None:return None
    return dict(incoming=t.L.h.arrival(r['events'],a),physical_touch=(a['near_contact'] or {}).get('ball'),
                paid=bool(a['near_landed']),answered=bool(a['near_landed'] and 1 in offers),
                first_cue=None if not r['tt413']['cues'] else r['tt413']['cues'][0],
                release=r['shot']['id'],whole_point=[r['score']['learner'],r['score']['opponent']])


def fit():
    p=t.seal()
    q={k:t.ROOT/f'practice-{k}.json.gz' for k in t.STAGES['practice']}
    if t.FIT.exists():
        v=_read(t.FIT)
        if v['protocol_sha256']!=_hash(t.PLAN) or any(_hash(Path(k))!=d for k,d in v['pins'].items()):
            raise ValueError('Frozen physical learning artifacts changed')
        return v
    old={k:t.L.h.finished(f,t.N['practice']) for k,f in q.items()};cards=p['decks']['practice']['assessment']
    if any(r['cards']!=cards for r in old.values()):
        raise ValueError('Changed paired practice cards')
    keys=[];values=[];physical=[];doses=[];tally=Counter();rescues=[]
    for j,c in enumerate(cards):
        rows=[old[k]['rows'][j] for k in t.STAGES['practice']]
        receipts=[exit_state(r) for r in rows];n=len(rows[0]['actions'])
        cue=next((m['first_cue'] for m in receipts if m is not None and m['first_cue'] is not None),None)
        distinct=len({e['incoming'] for e in receipts if e is not None})==1
        actuated=all(sum(m[2]>.02 for m in r['tt413']['metrics'][:n])>=3 for r in rows[1:])
        exact=bool(distinct and all(e is not None and e['first_cue'] is not None for e in receipts)
                   and all(e['first_cue']['packet']==cue['packet'] and e['first_cue']['tick']==cue['tick'] for e in receipts))
        if exact:
            k=cue['tick']
            our_public=[(r['actions'][:k],r['tt386']['sensor'][:k+1]) for r in rows]
            # Identical previous joint commands and measured public encoders are
            # required before claiming distinct genuine action effects.
            if any(a!=our_public[0] for a in our_public[1:]):
                raise ValueError('Geometry changed our pupil before the assigned transport')
        if exact and actuated:
            v=np.array([float(e['paid'])+.17*e['answered']+.025*max(0,min(e['whole_point'][0]-1,2)) for e in receipts])
            keys.append(t.feature(cue['packet']));values.append(v);doses.append(abs(receipts[1]['first_cue']['theta']))
            if not receipts[0]['answered'] and any(e['answered'] for e in receipts[1:]):rescues.append(c['id'])
        tally['exact']+=exact;tally['exact_with_real_dose']+=exact and actuated
        for k,x in zip(t.STAGES['practice'],receipts,strict=True):
            tally[k+'_paid_opening']+=bool(x and x['paid'])
            tally[k+'_answered_opening']+=bool(x and x['answered'])
        physical.append(dict(id=c['id'],grades=dict(zip(t.STAGES['practice'],receipts,strict=True)),
                             factually_paired=exact,actual_transport=True if actuated else False))
    proceed=bool(len(keys)>=5 and rescues)
    if proceed:
        np.savez_compressed(t.MODEL,x=np.array(keys),reward=np.array(values),doses=np.array(doses))
    f=dict(protocol_sha256=_hash(t.PLAN),pins={str(a):_hash(a) for a in (*q.values(),Path(__file__))},counts=dict(tally),
           powered_rescue_releases=rescues,advance=proceed,model_sha256=_hash(t.MODEL) if proceed else None,
           all_exact_or_missing=physical)
    _write(t.FIT,f)
    print('TT413 actual comparison',tally,'gains',rescues,'held advance',proceed,flush=True)
    return f


if __name__=='__main__':fit()
