"""Register disjoint practice only from actual, later ordinary stock receives."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np

from . import tt553_relative_practice as R, tt553_live as L
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt558_broader_practice')
PLAN=ROOT/'protocol.json'
FRAME=ROOT/'ordinary-receive-frame.json.gz'
SEED=5583109
CUTOFF=1200
LEGS=10
DEEP=-.685
ARCHIVES=('tt537_dense_streaks/streak-*-stock.json.gz',
          'tt527_shadow_replication/streak-*-stock.json.gz',
          'tt528_next_receipt/held-*-stock.json.gz',
          'tt532_protected_selector/fresh-*-stock.json.gz',
          'tt503_factored_servo/streak-*-phased.json.gz',
          'tt551_rally_curriculum/held-stock-*.json.gz',
          'tt549_signed_onset/fresh-*-stock.json.gz')


def closed_files():
    yield R.PLAN
    yield L.PLAN
    yield Path('artifacts/tt503_factored_servo/retention/protocol.json')
    for root in sorted(Path('artifacts').glob('tt55[67]_*')):
        yield from sorted(root.glob('**/*protocol.json'))
        yield from sorted(root.glob('**/*allocation*.json'))


def reserved(value):
    if isinstance(value,dict):
        for k,v in value.items():
            if k in ('id','release','raw_id') and isinstance(v,int):yield v
            if k in ('continuation_ids','reserve_ids','reserved_ids') and isinstance(v,list):
                yield from (j for j in v if isinstance(j,int))
            elif isinstance(v,(dict,list)):yield from reserved(v)
    elif isinstance(value,list):
        for x in value:yield from reserved(x)


def point(source):
    doc=_read(Path(source))
    if 'point' in doc:return doc['point']
    if not doc.get('complete') or not doc.get('points'):return None
    return doc['points'][0]


def fingerprint(p):
    return digest_json({k:v for k,v in p['shot'].items() if k!='id'})


def frame(exclusions):
    _,raw=R.S.match.measured()
    pool,_=R.S.match.measured()
    excluded={digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
              for i in exclusions if i in raw}
    root=Path('artifacts')
    seen=set();ids=set();population=[];sources=[];release_skips=Counter()
    for glob in ARCHIVES:
        for f in sorted(root.glob(glob)):
            p=point(f)
            if p is None:
                release_skips['missing-saved-complete-point']+=1
                continue
            i=p['card']['id'];fp=fingerprint(p)
            if i in exclusions or fp in excluded:
                release_skips['protected-release-or-fingerprint']+=1
                continue
            if i in ids or fp in seen:
                release_skips['duplicate-release-or-fingerprint']+=1
                continue
            ids.add(i);seen.add(fp);sources.append(str(f))
            a=p['placements']['delivered'];b=R.rally_outcomes(p['events'])
            if len(a)!=len(b):raise ValueError('Original ordinary legal opportunity census differs')
            if not a:release_skips['no-physical-delivery']+=1
            for j,(d,r) in enumerate(zip(a,b,strict=True)):
                hit=d['near_contact'];bounce=d['near_bounce'];far=d['far_contact']
                skip=('opening-not-in-later-target' if j==0 else 'late-receive-time-limit' if
                      j>LEGS or int(far['step'])>CUTOFF else 'no-near-bounce' if not bounce else
                      'unresolved' if r['reward'] is None else None)
                offset=(None if hit is None else
                        float(np.linalg.norm(np.asarray(hit['location'])-hit['racket'])))
                row=dict(id=i,source=str(f),leg=j,width=p['card']['exposure'],release_fingerprint=fp,
                         paid=r['legal'],powered=r['powered'],won=r['won_on_return'],touched=hit is not None,
                         contact_offset_m=offset,depth=(None if not bounce else
                                'deep' if bounce['location'][1]<DEEP else 'short'),
                         visible_later_limit=skip is None,zero_inclusion_reason=skip,
                         bounce=None if not bounce else bounce['location'],
                         arrived=None if not bounce else R.arrival(p['events'],d),
                         far_tick=int(far['step']),no_contact_until=int((hit or p['terminal'])['step']))
                population.append(row)
    return population,sources,dict(release_skips)


def choose(rows):
    rng=np.random.default_rng(SEED)
    W=('compact','lateral')
    eligible=[x for x in rows if x['visible_later_limit']]
    already=set();design={};by_width={}
    def draw(X,n,tag,force_actual=None):
        table={}
        for row in X:
            if row['id'] not in already:
                table.setdefault(row['id'],[]).append(row)
        ids=sorted(table);k=min(n,len(ids))
        C=[int(j) for j in rng.choice(ids,k,replace=False)]
        out=[]
        for i in C:
            v=sorted(table[i],key=lambda r:r['leg']);j=int(rng.integers(0,len(v)))
            row=dict(v[j],stratum=tag,inclusion_given_available=(k/len(ids))/len(v),
                     release_pool=len(ids),eligible_on_release=len(v),
                     force_full_audit=False)
            out.append(row);already.add(i)
        design[tag]=dict(request=n,releases=len(ids),receipts=sum(map(len,table.values())),allocated=k)
        if force_actual is not None and out:out[0]['force_full_audit']=True
        return out
    for w in W:
        A=[x for x in eligible if x['width']==w];P=[x for x in A if x['paid']]
        ordinary=draw(P,8,f'{w}/ordinary-paid',force_actual=True)
        if len(ordinary)!=8:raise ValueError('Need a balanced representative paid probability sample')
        failed=[]
        for depth in ('deep','short'):
            failed.extend(draw([x for x in A if not x['paid'] and x['touched'] and x['depth']==depth],
                               3,f'{w}/touch-fault/{depth}'))
        # Rare untouched faults are not substituted by an unrecorded open-space shot.
        gone=draw([x for x in A if not x['paid'] and not x['touched']],2,f'{w}/untouched-fault')
        distances=[x['contact_offset_m'] for x in P if x['contact_offset_m'] is not None]
        rim=float(np.quantile(distances,.75))
        edge=[]
        for depth in ('deep','short'):
            edge.extend(draw([x for x in P if x['depth']==depth and x['contact_offset_m'] is not None and
                             x['contact_offset_m']>=rim],1,f'{w}/rim-paid/{depth}'))
        if len(edge)<2:
            edge.extend(draw([x for x in P if x['contact_offset_m'] is not None and x['contact_offset_m']>=rim],
                             2-len(edge),f'{w}/rim-paid/available'))
        if len(failed)+len(gone)+len(edge)<10:
            failed.extend(draw([x for x in A if x['touched'] and not x['paid']],
                               10-len(failed)-len(gone)-len(edge),f'{w}/remaining-touched'))
        bank=[];bins=[ordinary,failed,gone,edge]
        while any(bins):
            for x in bins:
                if x:bank.append(x.pop(0))
        by_width[w]=bank
    B=[row for i in range(max(map(len,by_width.values()))) for w in W
       for row in by_width[w][i:i+1]]
    if len({r['release_fingerprint'] for r in B})!=len(B):
        raise ValueError('Practice release assigned twice')
    for i,c in enumerate(B):c['index']=i
    return B,design


def seal(protected=None):
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=h for k,h in p['pins'].items()):
            raise ValueError('Changed registered study or stock courses')
        return p
    paths=list(dict.fromkeys(closed_files()))
    if not any('tt556' in str(f) for f in paths):
        raise ValueError('Wait for exact TT556 reservation')
    ids={j for f in paths for j in reserved(_read(f))}
    ids.update(protected or [])
    rows,src,skips=frame(ids);P,design=choose(rows)
    F=Counter(f"{r['width']}/{int(r['paid'])}/{r['depth']}/{r['zero_inclusion_reason'] or 'eligible'}"
              for r in rows)
    ROOT.mkdir(exist_ok=True)
    selected={(r['id'],r['leg']) for r in P}
    _write(FRAME,dict(rows=[dict(r,selected=(r['id'],r['leg']) in selected) for r in rows],
          exact_stock_sources={f:_hash(Path(f)) for f in src},release_skips=skips,
          source_release_count=len(src),counts=dict(F)))
    sources=[Path(__file__),Path(R.__file__),R.PLAN,L.PLAN,R.mentor.PLAN,R.mentor.BANK,
             R.rails.stock.WEIGHTS,R.S.V.CAM_CHECKPOINT,FRAME,*paths,*[Path(x['source']) for x in P]]
    out=dict(schema='tt558-broader-physical-practice-only',seed=SEED,assignments=P,
        exclusions=sorted(ids),selection=design,frame_rows=len(rows),source_releases=len(src),
        cutoff=dict(max_far_control_tick=CUTOFF,max_later_leg=LEGS,deep_cm=DEEP*100.),
        pins={str(f):_hash(f) for f in sources},
        paid_design='Within width independently sample 8 eligible paid source releases uniformly without replacement; '
            'within chosen release choose one eligible paid receipt uniformly. Store both probabilities. Later '
            'enrichment draws are conditional on unused releases. Entire frame includes audited natural faults '
            'including those beyond available time and the fixed later-only restriction, which get zero inclusion.',
        intervention='Original TT553 exact stock until the first eligible public phase of each targeted natural later receipt. '
            'Half enacted on each eligible cut. Full only when both achieved stock and half outcomes leave a plausible '
            'additional physical gain (missed current or next, uncertain half) with one preassigned paid ceiling audit per width. '
            'At actual target pay revert immediately to original near stock for the following real reply. Save actual controls, '
            'observed cut, prefix/event parity, undeliveries and unresolved outcomes. No nominal reward.',
        comparison_scope='Reserve practice only. Keep all 16 original TT553 released cuts unchanged and entirely outside training. '
            'Do not register or run independent whole-game assessments until a physical pupil comparison earns them.')
    _write(PLAN,out)
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--protected',nargs='*',type=int);a=cli.parse_args()
    p=seal(a.protected)
    print([(r['id'],r['leg'],r['width'],r['depth'],r['stratum']) for r in p['assignments']],flush=True)
    print('population',p['frame_rows'],p['source_releases'],'assignments',len(p['assignments']),flush=True)
