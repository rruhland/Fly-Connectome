"""Exact action-only evidence of a newly earned early-prefix intervention."""
from argparse import ArgumentParser
import os

from . import tt505_earned_prefix as t,tt462_streak_witness as audit
from .tt4_transfer_trial import _hash,_read,_write


OUT=t.ROOT/'native-prefix-witness.json'


def proof():
    plan=t.seal();R=_read(t.RESULT);wins=[(j,r['data']['search']) for r in R['rows'] for j in [r['group']]
            if r['data']['search']['earned'] and r['data']['search']['actual_powered'] and not r['data']['search']['baseline_legal']];
    if not wins:return None
    i,e=max(wins,key=lambda z:z[1]['continuation']-z[1]['baseline_score']);case=next(r for r in plan['cases'] if r['origin']['id']==i);
    o=case['origin'];card,shot=o['card'],o['shot'];tags={};refs={}
    for name,p in [('stock',t.src.CONTROL),('cheap',t.CHEAP),('search',t.SEARCH)]:
        a=next(q for q in _read(p)['rows'] if q['key']==str(i));tags[name]=a['result']['record'] if name=='stock' else a['record'];refs[name]=_hash(p)
    P={};
    with audit.court(_read(t.STOCK.source.PLAN)['ready']) as (a,clearance):
        for role,d in tags.items():
            replay=dict(card=card,shot=shot,actions=d['actions'],events=d['events'],placements=d['placements']);
            with t.STOCK.local.partner.enabled([]):P[role]=audit.replay_point(a,clearance,replay,'tt505-'+role)
    score=[p['stats']['near'] for p in P.values()];comp=next(x for x in R['rows'] if x['group']==i);
    if score!=[e['baseline_score'],comp['data']['cheap']['continuation'],e['continuation']]:raise ValueError('Independent native proof changed trajectories')
    L=tags['search']['leases'];actual=len([x for x in L if x['mode']=='search' and x['material']]);
    r=dict(id=i,receipt=o['leg']+1,baseline=score[0],cheap=score[1],early_mentor=score[2],refs=refs,
           sole_teacher_ownership_first=min(q['t'] for q in L if q['material']),sole_teacher_ownership_last=max(q['t'] for q in L if q['material']),
           actual_search_material_clocks=actual,earned_after_handoff=e['handoff_clocks'],stats=P,
           clear=all(w['clearance']['clear'] for w in P.values()));
    _write(OUT,r);return r


def autonomous():
    from . import tt505_paid_pupil as pupil
    G=_read(pupil.SCORE);p=t.seal();
    H=[z for z in G.get('rows',[]) if z['data']['earned'] and z['data']['actual_powered'] and not z['data']['baseline_legal']];
    if not H:return None
    z=max(H,key=lambda d:d['data']['continuation']-d['data']['baseline_score']);i=z['id'];case=next(a['origin'] for a in p['cases'] if a['origin']['id']==i)
    A=next(q['result']['record'] for q in _read(t.src.CONTROL)['rows'] if q['key']==str(i));
    B=next(q for q in _read(pupil.LOO)['rows'] if q['key']==str(i));
    if B['actual_search'] or B['search_n'] or any(q['mode']!='pupil' for q in B['record']['leases']):
        raise ValueError('Pupil file actually included a mentor or original cheap intervention')
    V={};
    with audit.court(_read(t.STOCK.source.PLAN)['ready']) as (arena,clear):
        for tag,r in (('stock',A),('pupil',B['record'])):
            q=dict(card=case['card'],shot=case['shot'],actions=r['actions'],events=r['events'],placements=r['placements']);
            with t.STOCK.local.partner.enabled([]):V[tag]=audit.replay_point(arena,clear,q,'tt505-'+tag)
    if [q['stats']['near'] for q in V.values()]!=[z['data'][k] for k in ('baseline_score','continuation')]:
        raise ValueError('Release-excluded matching changed in action-only replay')
    result=dict(scope='Autonomous single receive transfer within the development roster, whole release excluded from fitting',
                id=i,leg=z['leg'],proofs=V,comparison=z['data'],pupil_tape=_hash(pupil.LOO),
                clear=all(a['clearance']['clear'] for a in V.values()));
    _write(t.ROOT/'native-autonomous-witness.json',result);return result


if __name__=='__main__':
    x=ArgumentParser(description=__doc__);x.add_argument('--core',type=int,default=4);x.add_argument('--pupil',action='store_true');a=x.parse_args();os.sched_setaffinity(0,{a.core});
    if a.pupil:
        r=autonomous();print(None if r is None else (r['id'],r['comparison']['baseline_score'],r['comparison']['continuation'],r['clear']),flush=True)
    else:
        r=proof();print(None if r is None else (r['id'],r['baseline'],r['cheap'],r['early_mentor'],r['clear']),flush=True)
