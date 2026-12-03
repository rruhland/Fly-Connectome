"""Continue the accepted matched recovery under the original live near feedback."""
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt457_far_net_recovery as known
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

T=known.T;ROOT=known.ROOT;PLAN=ROOT/'continuation-protocol.json'
SEED=457907


def planned():
    matched=ROOT/'matched.json.gz'
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed paired reissue or trial code')
        return p
    known.seal();baseline=_read(matched)['rows']
    if len(baseline)!=len(known.CASES):raise ValueError('Wait for the full protected matched cohort before sealing continuation')
    selected=[(r['scope'],r['id']) for r in baseline if r['scope']=='tt444'
                         and r['roles'][1]['actual_overrides'] and any(z['accepted'] for z in r['roles'][1]['actual_overrides'])]
    if not selected:raise ValueError('No attempted physical far interception branch to complete')
    pool=T.C.mixed.h.old.base.low.pool;raw=pool.measured_launches(T.G.FEEDS)
    _,_,used,deny,bounds,_=pool.reference.candidate_pool()
    manifests=set(T.G.manifests(before=459));
    for f in Path('artifacts').glob('tt4[4-5][0-9]_*'):
        if f==ROOT:continue
        manifests.update(f.glob('*plan.json'));manifests.update(f.glob('**/protocol.json'))
    for f in manifests:
        for x in T.G.fresh.records(_read(f)):
            j=x.get('id',x.get('release'))
            if isinstance(j,int):deny.add(j)
            used.update(x[k] for k in ('seed','reply_seed') if isinstance(x.get(k),int))
    def fp(j):return digest_json({k:v for k,v in pool.rotate(raw[j]).items() if k!='id'})
    denied={fp(j) for j in deny if j in raw};ids=[]
    for j in sorted(pool.eligible(raw,deny,bounds)):
        if j%16==4 and fp(j) not in denied:ids.append(j);denied.add(fp(j))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def rs():
        while (s:=int(rng.integers(1,2**30))) in used:continue
        used.add(s);return s
    cards=[dict(pool.card(j,'full',k,rs()),opening='random',profile='reach',reply_seed=rs(),probe=False)
           for k,j in enumerate(ids[:8])]
    p=dict(pins={str(f):_hash(f) for f in (Path(__file__),matched,known.PLAN,T.PLAN)},
           direct_witness=selected,independent=cards,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cards},
           scope='The archived action tape ended before the new far stroke could land. Reissue with the original unmodified '
                 'causal near actor running for as long as the ball actually remains in play. Do not make a shortened game count. '
                 'Test the otherwise unchanged opt-in far following eight independent complete points if the witnessed '
                 'restored branch really delivers its native legal far hit, and known protected points reproduce unchanged. '
                 'No far activity counts as a learner-score change or loses credit for a prior legal near return.')
    _write(PLAN,p);print('TT457 complete point allocations',selected,[c['id'] for c in cards],flush=True);return p


def one(world,ref,c,s,role):
    audit=[]
    with known.forward_net(audit) if role=='new' else nullcontext():
        r=T.point(world,c,s,ref,'frozen','held',c['index'])
    if r['state']!='point':raise ValueError('A scored witness must reach native termination')
    r['actual_overrides']=audit; r['stroke_rewards']=rally_outcomes(r['events']);
    # Point awards after a missed far reply have no authority over an earned own legal score.
    if sum(x['reward'] for x in r['stroke_rewards'])!=r['score']['learner']:raise ValueError('Lost an earned near reward')
    return r


def compare(a,b):
    p=a['placements']['requested'];q=b['placements']['requested'];n=min(len(p),len(q));
    if any(x['target']!=y['target'] or x.get('portfolio')!=y.get('portfolio') for x,y in zip(p[:n],q[:n],strict=True)):
        raise ValueError('Versioned opponent altered its original independent draw')
    if not b['actual_overrides'] and (a['events']!=b['events'] or a['actions']!=b['actions']):
        raise ValueError('Untriggered full point changed')
    return dict(near=[a['score']['learner'],b['score']['learner']],far=[a['score']['opponent'],b['score']['opponent']],
                real_changes=b['actual_overrides'],same=bool(a['events']==b['events'] and a['actions']==b['actions']))


def run():
    p=planned();d=ROOT/'complete-witness.json.gz';e=ROOT/'new-full-points.json.gz';F=known._read(ROOT/'matched-results.json');
    ref=T.recall('cold','held')
    if not d.exists():
        out=[]
        with T.b.world() as a:
            for scope,i in p['direct_witness']:
                src,c,s,ready=known.info(scope,i);old=one(a,ref,c,s,'base');new=one(a,ref,c,s,'new');
                stats=compare(old,new)
                if old['actions']!=src['actions'] or digest_json(old['events'])!=digest_json(src['events']):
                    raise ValueError('Exact original direct near actor failed historical baseline reproduction')
                first=new['actual_overrides'][0]['time'];start=max(x['time'] for x in old['events'] if x['kind']=='legal_return' and x['side']==1)
                before=lambda x:[z for z in x['events'] if z['time']<=start]
                if before(old)!=before(new):raise ValueError('Actual near earning before the new far strike changed')
                prefix=int(np.ceil(start/T.MP.DT-1e-7));
                if old['actions'][:prefix]!=new['actions'][:prefix]:raise ValueError('Different near commands through the preserved own award')
                out.append(dict(id=i,challenge_clock=first,own_score_preserved_at=start,comparison=stats,original=old,with_recovery=new));
                print('TT457 full physical witness',i,stats['near'],stats['far'],flush=True)
        _write(d,dict(protocol=_hash(PLAN),rows=out))
    q=_read(d)
    if not F['all_controls_preserved'] or not any(r['comparison']['far'][1]>r['comparison']['far'][0] for r in q['rows']):return None
    full=_read(e) if e.exists() else dict(protocol=_hash(PLAN),rows=[])
    if full['protocol']!=_hash(PLAN):raise ValueError('Changed independent physical opponent')
    with T.b.world() as a:
        for c in p['independent'][len(full['rows']):]:
            t=process_time();shot=p['shots'][str(c['id'])];old=one(a,ref,c,shot,'base');new=one(a,ref,c,shot,'new')
            stats=compare(old,new);full['rows'].append(dict(id=c['id'],original=old,with_recovery=new,comparison=stats,cpu_s=process_time()-t));
            _write(e,full);print('TT457 independent',c['id'],stats['near'],stats['far'],stats['same'],flush=True)
    data=dict(protocol=_hash(PLAN),witness_sha256=_hash(d),fresh_sha256=_hash(e),
              independently_changed=sum(not r['comparison']['same'] for r in full['rows']),
              scores={k:[r['comparison'][k] for r in full['rows']] for k in ('near','far')})
    _write(ROOT/'results.json',data);return data


if __name__=='__main__':run()
