"""Physically separate the stationary archive from uptake of new practice."""
from argparse import ArgumentParser
from multiprocessing import Value

import numpy as np

from . import tt435_sequential_effects as t
from . import tt435_effect_report as report
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

FILE=t.ROOT/'held-archive-only.json.gz'
ART=t.ROOT/'archive-control-results.json'
CONFIRM=t.ROOT/'confirmation-plan.json'
SEED=43540231


def confirm():
    """Freeze independent new requests before choosing confirmation candidates."""
    if CONFIRM.exists():return _read(CONFIRM)
    p=t.seal();ref=t.C.mixed.h.old.base.low.pool;raw=ref.measured_launches(t.G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    for f in t.G.manifests(before=440):
        for z in t.G.fresh.records(_read(f)):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    for d in p['decks'].values():
        for z in d['assessment']:
            deny.add(z['id']);seeds.update(z[k] for k in ('seed','reply_seed'))
    def fp(j):return digest_json({k:v for k,v in ref.rotate(raw[j]).items() if k!='id'})
    held={fp(j) for j in deny if j in raw};options=[]
    for j in sorted(ref.eligible(raw,deny,bounds)):
        if j%16!=10 or fp(j) in held:continue
        held.add(fp(j));options.append(j)
    rng=np.random.default_rng(SEED)
    def rs():
        while (x:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(x);return x
    cards=[dict(ref.card(j,'full',i,rs()),opening='random',profile='reach',reply_seed=rs())
           for i,j in enumerate(rng.permutation(options).tolist()[:144])]
    cards.sort(key=lambda c:t.C.central_draw(c,0)[0]);sel=[]
    for part in np.array_split(np.arange(len(cards)),4):
        sel.extend(cards[i] for i in rng.choice(part,6,replace=False))
    rng.shuffle(sel);s=[dict(c,index=i) for i,c in enumerate(sel)]
    deck=dict(assessment=s,shots={str(c['id']):ref.rotate(raw[c['id']]) for c in s},cap=t.G.CAP,assignment_seed=SEED)
    _write(CONFIRM,deck);print('TT435 independent confirmation sealed',[c['id'] for c in s],flush=True)
    return deck


def static(core):
    p=t.seal();d=p['decks']['held'];v=t.initial()
    x=_read(FILE) if FILE.exists() else dict(protocol=_hash(t.PLAN),prior=_hash(t.ARCHIVE),role='archive-only',
                                             same_deck=_hash(t.ROOT/'held-plan.json'),rows=[])
    if x['prior']!=_hash(t.ARCHIVE) or x['same_deck']!=_hash(t.ROOT/'held-plan.json') or x['protocol']!=_hash(t.PLAN):
        raise ValueError('One genuine frozen archival policy, not a refit or altered deck')
    if [r['id'] for r in x['rows']]!=[c['id'] for c in d['assessment'][:len(x['rows'])]]:
        raise ValueError('Archive-only reissue cannot drop a native point')
    t.t.world_init([core],Value('i',0));model=t.Effect(v['outcome'],v['body'])
    for c in d['assessment'][len(x['rows']):]:
        r,_=t.actual_game(t.t.WORLD,c,d['shots'][str(c['id'])],model,False)
        r['before']=r['after']=dict(outcome=len(v['outcome']),body=len(v['body']))
        r['new']=dict(outcome=[],body=[],actual_signed_probes=[])
        x['rows'].append(r);_write(FILE,x)
        print('TT435 static',c['index']+1,c['id'],r['own'],r['far'],r['paid_power'],flush=True)
    return x


def summarize():
    h=t._read(FILE)['rows'];d={k:t._read(t.ROOT/f'held-{k}.json.gz')['rows'] for k in t.ROLES}
    if any(len(x)!=t.N['held'] for x in [h,*d.values()]):raise ValueError('The exact paired point panel is incomplete')
    out=dict(protocol=_hash(t.PLAN),archive_only_tape=_hash(FILE),archive=report.contacts(h),
             archive_vs_base=report.pair(d['frozen'],h),after_updates_vs_archive=report.pair(h,d['carried']))
    _write(ART,out);print('TT435 archive-only',out['archive']['scores'],out['archive']['median'],out['archive']['counts'],
                          out['after_updates_vs_archive']['score_delta'],flush=True)
    return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('run',choices=('confirm-seal','static','report'));a.add_argument('--core',type=int,default=2)
    q=a.parse_args()
    if q.run=='confirm-seal':confirm()
    elif q.run=='static':static(q.core)
    else:summarize()
