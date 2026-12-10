"""Evaluate two frozen archive motor priors on complete actual native streaks."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import tt562_rehearsal_course as R, tt571_consolidation as C
from . import tt577_archive as A, tt577_joint_atlas as M
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT=A.ROOT
PLAN=ROOT/'native-protocol.json'
RESULT=ROOT/'full-games.json'
ROLES=('tt553','pooled','atlas')
SEED=5777739
N=8


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=v for f,v in p['pins'].items()):
        raise ValueError('Changed registered native direct arm or corpus')
    return p


def seal():
    if PLAN.exists():
        return check()
    M.load();C.A.check();a=_read(A.MANIFEST);q=_read(C.A.PLAN)
    used={r['id']for k in ('rows','matched_rows')for r in a[k]}
    fingerprints={r['flight']for k in ('rows','matched_rows')for r in a[k]}
    with patch.multiple(R,ROOT=ROOT,NEW={'fresh':N},SEED=SEED):
        deck,files=R.fresh_decks()
    d=deck['fresh']
    if used&set(map(int,d['fingerprints'])) or fingerprints&set(d['fingerprints'].values()):
        raise ValueError('New cards shared a training release or measured physical launch')
    cand=[]
    for i,r in enumerate(q['retention']):
        f=C.dest('retention',i,'tt553')
        z=_read(f)
        if not z['complete']:
            continue
        touched={p['card']['id']for p in z['points']}
        shots={A.launch(p['shot'])for p in z['points']}
        if used&touched or fingerprints&shots:
            continue
        cand.append(dict(index=i,width=r['width'],id=r['id'],returns=z['returns'],
                         exact_prior_origin=str(f),sha256=_hash(f)))
    by=[sorted((r for r in cand if r['width']==w),key=lambda s:(-s['returns'],s['id']))[:2]
        for w in ('compact','lateral')]
    if min(map(len,by))!=2:
        raise ValueError('Need two dense-fit-disjoint paid old controls per width')
    old=[r for pair in zip(*by,strict=True) for r in pair]
    pins=[Path(__file__),Path(M.__file__),Path(A.__file__),A.MANIFEST,M.FIT,M.MODEL,M.REPORT,
          C.A.PLAN,C.EXAM,C.A.skill.P.TRAIN,Path(C.A.skill.P.__file__),
          Path(C.A.roi.__file__),*[Path(d['exact_prior_origin'])for d in old]]
    plan=dict(schema='tt577-frozen-full-native-direct-motor-exam',roster=d,seed=SEED,
              archive_registries_scanned=files,old=old,pins={str(f):_hash(f)for f in pins},
              method='Eight fresh measured independent matched compact/lateral full streaks. All three '
                     'arms run with normal physical TT478, qualified ROI, normal 60Hz commands, standard '
                     'native legal credit and genuine win/no-feed carry. Actual score distributions, '
                     'matched opening changes and all terminal reasons retained. No assignment by score.',
              retention='Two strongest prior paid TT553 controls per width disjoint from every dense fit '
                        'or matched lesson at release and physical launch level including realized carried '
                        'points. Reuse the previously exact qualified actual original TT553 streams. '
                        'Execute both frozen new direct feedback laws on every full old control.',
              primary='Atlas is one selected coherent causal chart, versus unchanged TT553 and equal-'
                      'capacity same-data pooled fit. Coherent or pooled output can beat its one-step '
                      'imitation rank through physical effects. This bounded physical assessment cannot '
                      'qualify a deployment or 24-start milestone. No refit after seeing any game.')
    _write(PLAN,plan)
    print('TT577 sealed native',_hash(PLAN),'fresh',[r['id']for r in d['assessment']],
          'old',[(r['id'],r['returns'])for r in old],flush=True)
    return plan


def file(stage, i, role):
    return ROOT/f'{stage}-{i:02}-{role}.json.gz'


def scope(p,stage,i):
    if stage=='fresh':
        return p['roster'],i,p['roster']['assessment'][i]['id']
    return C.context(C.A.check(),'retention',p['old'][i]['index'])


def play(core,part,parts):
    p=check()
    model=M.load()
    C.A.S.C.worker([core])
    for stage, n in (('fresh',N),('old',len(p['old']))):
        for i in range(n):
            if i%parts!=part:
                continue
            d,k,r=scope(p,stage,i)
            roles=ROLES if stage=='fresh' else ROLES[1:]
            rotation=i%len(roles)
            for role in (*roles[rotation:],*roles[:rotation]):
                dst=file(stage,i,role)
                z=_read(dst) if dst.exists() else dict(index=i,role=role,stage=stage,
                    protocol=_hash(PLAN),points=[],returns=0,complete=False)
                if z['protocol']!=_hash(PLAN) or z['role']!=role:
                    raise ValueError('Saved actual task differs')
                if not z.get('censored'):
                    C.A.S.match.verify_stream(z,d,k)
                while not z['complete'] and not z.get('censored'):
                    j=len(z['points']);card,shot=C.A.S.match.serve(d,k,j)
                    q=C.episode(card,shot,j,z['returns'],M.Player(role,model))
                    z['points'].append(q)
                    if q['reason']=='timeout':
                        z['censored']=True
                    else:
                        z.update(complete=q['reason']=='arm_fault',returns=q['closing_count'])
                        C.A.S.match.verify_stream(z,d,k)
                    _write(dst,z)
                print('TT577 actual',stage,i,r,role,z['returns'],z.get('censored',False),
                      sum(q['changed']for q in z['points']),flush=True)


def measures(z):
    s=z['points'];p=[a for q in s for a in rally_outcomes(q['events'])]
    return dict(score=z['returns']if z['complete']else None,
                lower_bound=sum(len(q['counted_times'])for q in s),
                powered=sum(a['powered']for a in p),opening=p[0]['legal']if p else None,
                points=len(s),max_unbroken=max(len(q['counted_times'])for q in s),
                censored=z.get('censored',False),changed=sum(q.get('changed',0)for q in s),
                supported=sum(w['supported']for q in s for w in q.get('windows',[])),
                offered=sum(len(q.get('windows',[]))for q in s),
                cpu=sum(q['point_cpu_s']for q in s))


def report():
    p=check()
    results={}
    for stage,n in (('fresh',N),('old',len(p['old']))):
        rows=[]
        for i in range(n):
            d,k,r=scope(p,stage,i)
            parts={}
            for role in ROLES:
                f=(Path(p['old'][i]['exact_prior_origin']) if role=='tt553' and stage=='old'
                   else file(stage,i,role))
                z=_read(f)
                if z['complete']:
                    C.A.S.match.verify_stream(z,d,k)
                elif not z.get('censored'):
                    raise ValueError('Incomplete actual arm result')
                parts[role]=dict(**measures(z),sha256=_hash(f))
            rows.append(dict(index=i,id=r,width=d['assessment'][k]['exposure'],roles=parts))
        totals={}
        for role in ROLES:
            s=[v['roles'][role]for v in rows]
            v=[q['score']for q in s if q['score']is not None]
            totals[role]=dict(scores=[q['score']for q in s],uncapped_total=sum(v),complete=len(v),
                      median=median(v)if len(v)==n else None,zeros=v.count(0),
                      best=max(q['max_unbroken']for q in s),changed=sum(q['changed']for q in s),
                      powered=sum(q['powered']for q in s),
                      opening_losses=sum(q['opening']is False for q in s),
                      supported=sum(q['supported']for q in s),offered=sum(q['offered']for q in s))
        deltas={}
        for first,second in (('atlas','tt553'),('pooled','tt553'),('atlas','pooled')):
            d=[q['roles'][first]['score']-q['roles'][second]['score'] for q in rows
               if q['roles'][first]['score']is not None and q['roles'][second]['score']is not None]
            deltas[first+'_'+second]=dict(deltas=d,longer=sum(v>0 for v in d),
                shorter=sum(v<0 for v in d),same=d.count(0),
                opening_gained=sum(q['roles'][first]['opening']is True
                                   and q['roles'][second]['opening']is False for q in rows),
                opening_lost=sum(q['roles'][first]['opening']is False
                                 and q['roles'][second]['opening']is True for q in rows))
        results[stage]=dict(rows=rows,totals=totals,paired=deltas)
    _write(RESULT,dict(protocol=_hash(PLAN),results=results))
    print('TT577 full actual', {k:v['totals']for k,v in results.items()},flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','play','report'))
    a.add_argument('--core',type=int,default=3)
    a.add_argument('--part',type=int,default=0)
    a.add_argument('--parts',type=int,default=2)
    q=a.parse_args()
    if q.stage=='play':
        play(q.core,q.part,q.parts)
    else:
        globals()[q.stage]()
