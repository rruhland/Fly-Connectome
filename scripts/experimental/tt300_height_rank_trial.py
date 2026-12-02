"""Paired standing-arm TT273 commissioning changing only high-target proxy height."""
from argparse import ArgumentParser
from contextlib import closing
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt29_partner as mechanics, tt54_opponent_approx as rank
from . import tt273_cell_opponent as stock, tt273_cell_commission as station
from . import tt278_fresh_cell_transfer as existing
from .tt253_native_bounce import kernel as bounce_kernel
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches, TABLE_TOP
from .tt31_curriculum import card
from .tt31_ready import centered

ROOT=Path('artifacts/tt300_height_rank_trial')
PROTOCOL=ROOT/'protocol.json'
TAPES=ROOT/'points.json.gz'
SOURCE=Path(rank.__file__).with_suffix('.cpp')
BASE_KERNEL=rank.compiled
SEED=300021226
HIGH=12
OTHER=4


def revised(text):
    old='p[2]<top+.42'
    if text.count(old)!=1:
        raise ValueError('Reviewed compiled score predicate changed')
    return text.replace(old,'p[2]<std::max(top+.42,goal[2]+.08)')


@lru_cache(maxsize=1)
def high_kernel():
    work=TemporaryDirectory(prefix='tt300-high-rank-')
    c=Path(work.name)/'rank.cpp'; c.write_text(revised(SOURCE.read_text()))
    target=c.with_suffix('.so')
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(c),'-o',str(target)],check=True)
    f=ctypes.CDLL(str(target)).approximate_flight
    t=BASE_KERNEL()
    if t is None:
        raise ValueError('Both arms must use the same compiled ranking infrastructure')
    f.argtypes=t[0].argtypes; f.restype=t[0].restype
    return f,work


class HeightPartner(stock.CellPartner):
    def _plan(self,*a,**kw):
        original=mechanics._flight_approx

        def score(*x):
            # During ReactivePartner's loop `sector` is the option currently
            # being considered, not the original first draw or a later result.
            option=self.requests[-1]['sector']
            if not option.startswith('cell:') or int(option.split(',')[1])<25:
                return original(*x)
            audit=getattr(self,'score_audit',None)
            control=original(*x) if audit is not None else None
            with patch.object(rank,'compiled',high_kernel):
                result=rank.approximate(*x)
            if audit is not None:
                preview=lambda s:[int(i) for i in np.argsort(s) if np.isfinite(s[i])][:18]
                a,b=preview(control),preview(result)
                audit.append(dict(option=option,candidates=len(result),changed_scores=int(np.sum(result!=control)),
                                  newly_finite_scores=int(np.sum(np.isfinite(result)&~np.isfinite(control))),
                                  first_18_ranked_equal=a==b,entering_first_18=len(set(b)-set(a))))
            return result

        with patch.object(mechanics,'_flight_approx',score):
            return super()._plan(*a,**kw)


def arena(modified):
    a=stock.arena()
    if modified:
        a.partner=HeightPartner(a,fallback=True)
    return a


def seal():
    ROOT.mkdir(parents=True,exist_ok=True)
    if PROTOCOL.exists():
        return checked()
    feed=existing.train.FEEDS
    source=existing.BANKS['after']
    measured=measured_launches(feed)
    # Roster history only. Never read an assigned game's results when
    # selecting an ID, opening stratum or alternate condition.
    sources=list(existing.historical_paths())
    for directory in sorted(Path('artifacts').glob('tt[0-9]*')):
        size=''.join(c for c in directory.name[2:].split('_')[0] if c.isdigit())
        if size and 278<=int(size)<=299 and directory.is_dir():
            sources.extend(p for p in sorted(directory.glob('*.json')) if 'protocol' in p.stem or p.stem.endswith('-plan'))
    blocked=set(); used_seeds=set()
    for path in sources:
        for x in existing.records(_read(path)):
            ident=x.get('id',x.get('release'))
            if ident in measured:
                blocked.add(ident)
            used_seeds.update(x[k] for k in ('seed','reply_seed') if isinstance(x.get(k),int))
    def measured_key(i):
        return tuple(v for k,v in sorted(measured[i].items()) if k!='id')
    known={measured_key(i) for i in blocked}
    pool=[]
    for ident,row in sorted(measured.items()):
        x=np.asarray([row[k] for k in existing.KEYS]); key=measured_key(ident)
        if key not in known and np.all(x>existing.BASE_LOW-existing.MARGIN) and np.all(x<existing.BASE_HIGH+existing.MARGIN):
            pool.append(ident);known.add(key)
    rng=np.random.default_rng(SEED)
    def seed():
        while (i:=int(rng.integers(1,2**30))) in used_seeds:
            continue
        used_seeds.add(i);return i
    nonhigh=['moderate_new','low_or_wide_new','new_depth','new_depth']
    if len(pool)>=HIGH+OTHER:
        strata=rng.permutation(['high_new']*HIGH+nonhigh)
        picks=list(zip(rng.choice(pool,HIGH+OTHER,replace=False),strata,strict=True))
        roster_provenance='Unseen measured releases from the wider bound filter'
    else:
        # All usual measured records have been named in existing plans.
        # Reuse recorded inputs prospectively under NEW independent seeds,
        # with equal blocks from the four preexisting assessment assignments.
        # No row from an observed point is used by the selector.
        held=[Path('artifacts')/d/'protocol.json' for d in ('tt278_fresh_cell_transfer','tt287_ordinary_cell_learning',
               'tt291_full_memory_course','tt294_earned_retention')]
        picks=[]; deny=set()
        for path,ctrl in zip(held,nonhigh,strict=True):
            possible=[q['id'] for q in _read(path)['assessment'] if measured_key(q['id']) not in deny]
            ids=rng.choice(possible,4,replace=False)
            deny.update(measured_key(i) for i in ids)
            picks.extend(zip(ids,['high_new']*3+[ctrl],strict=True))
        picks=[picks[j] for j in rng.permutation(len(picks))]
        roster_provenance='Four records from each existing preassigned held roster; all independent new seeds, no outcome read'
    cards=[dict(card(int(i),'full',j,seed()),atlas_stratum=str(t),opening='random',profile='reach',reply_seed=seed())
           for j,(i,t) in enumerate(picks)]
    items=[Path(stock.__file__),Path(mechanics.__file__),Path(station.__file__),SOURCE,
           Path(rank.__file__),stock.ROUTES,stock.ATLAS,*stock.OFFER_SOURCES,source,feed]
    p=dict(seed=SEED,cards=cards,ready=_read(source)['ready'],shots={str(c['id']):measured[c['id']] for c in cards},
           archived_assignment_sources={str(f):_hash(f) for f in sources}, exclusion_count=len(blocked),available=len(pool),
           roster_provenance=roster_provenance,
           inputs={str(f):_hash(f) for f in items}, fixed_proposed_stroke_grid=True,
           max_verified_per_option=18, high_old_cap_m=TABLE_TOP+.42,new_proxy_rule='max(1.20, requested z + .08) only for high cells',
           gate='New ranker is a geometric feasibility direction only if at least two high first offers acquire exact native selected-cell '
                'crossings that stock lacks, with no extra legal-feed delivery loss, and all non-high complete event tapes exact. '
                'Preserve all paired launches, attempts, misses, alternatives, and standing-arm contact censors.')
    _write(PROTOCOL,p)
    print('sealed', len(blocked),len(pool),[(c['id'],c['atlas_stratum']) for c in cards],flush=True)
    return p


def checked():
    p=_read(PROTOCOL)
    if any(_hash(Path(f))!=v for f,v in p['inputs'].items()):
        raise ValueError('Physical setup or roster input changed')
    return p


def first_receipt(r):
    q=r['observations'][0] if r['observations'] else {}
    o=r['placements']['delivered'][0] if r['placements']['delivered'] else None
    requests=r['placements']['requested']
    end=requests[1]['time_s'] if len(requests)>1 else float('inf')
    feed=any(e['kind']=='legal_return' and e['side']==1 and e['time']<end for e in r['events'])
    chose=q.get('selected') or {}
    high=chose.get('cell',[0,0,0])[1]>=25
    if q.get('considered') and max(t['verified'] for t in q['considered'])>18:
        raise ValueError('Verified finalist budget changed')
    w=q.get('exact_selected_cell') if high else None
    native_high_trials=[t for t in q.get('considered',()) if t['sector'].startswith('cell:') and int(t['sector'].split(',')[1])>=25]
    return dict(eligible_legal_feed=feed,legal_delivery=bool(o),ranks_tested=len({t['rank'] for t in q.get('considered',())}),
                first_options_tested=sum(t['rank']<3 for t in q.get('considered',())),
                high_native_trials=dict(calls=len(native_high_trials),verified=sum(t['verified'] for t in native_high_trials),
                    legal_bounces=sum(t['isolated_legal_bounces'] for t in native_high_trials),
                    cell_certificates=sum(t['same_sector_geometry'] for t in native_high_trials)),
                forecast_high_option_passed=high,high_native_exact=w,
                other_high_native=[a for a in q.get('proofs',()) if a['cell'][1]>=25],
                first_fallback=bool(o and not chose.get('cell')),selected=chose or None,
                native_near_touch_censored=bool(o and o['near_contact']),reason=r['reason'],
                actual_events_sha256=digest_json(r['events']),requests=requests,
                first_bounce=o['near_bounce'] if o else None)


def run():
    p=checked(); ranker=rank.compiled()
    if ranker is None or high_kernel() is None or bounce_kernel() is None:
        raise ValueError('Require warmed native compilations')
    rep=_read(TAPES) if TAPES.exists() else dict(protocol_sha256=_hash(PROTOCOL),pairs=[])
    if rep['protocol_sha256']!=_hash(PROTOCOL):
        raise ValueError('Cannot resume changed slate')
    with centered(p['ready']), closing(arena(False)) as baseline, closing(arena(True)) as alternative:
        for j,c in enumerate(p['cards'][len(rep['pairs']):],len(rep['pairs'])):
            pair={}
            for role in (('raised','stock') if j%2 else ('stock','raised')):
                with patch.object(mechanics,'_flight_approx',rank.approximate):
                    pair[role]=station.play(alternative if role=='raised' else baseline,c,p['shots'][str(c['id'])])
            a,b=(first_receipt(pair[r]) for r in ('stock','raised'))
            for m in (a,b):
                if m['requests'] and m['requests'][0]['portfolio']!=stock.portfolio(c,0):
                    raise ValueError('Original portfolio draw changed')
            if a['requests'] and b['requests']:
                ka,kb=a['requests'][0],b['requests'][0]
                if any(ka[k]!=kb[k] for k in ('time_s','observed_ball','observed_incoming','observed_spin','carriage')):
                    raise ValueError('Pair changed before far planning')
            rep['pairs'].append(dict(card=c,stock=pair['stock'],raised=pair['raised']))
            _write(TAPES,rep)
            print(c['id'],c['atlas_stratum'],[(r['legal_delivery'],bool(r['high_native_exact']),r['first_fallback'],
                  r['ranks_tested']) for r in (a,b)],flush=True)


def report():
    p=checked(); rep=_read(TAPES)
    if rep['protocol_sha256']!=_hash(PROTOCOL) or [r['card'] for r in rep['pairs']]!=p['cards']:
        raise ValueError('Wait for every preassigned paired release')
    out=[]
    for pair in rep['pairs']:
        item=dict(card=pair['card'],**{r:first_receipt(pair[r]) for r in ('stock','raised')})
        item['events_match']=item['stock']['actual_events_sha256']==item['raised']['actual_events_sha256']
        out.append(item)
    high=[r for r in out if r['card']['atlas_stratum']=='high_new']; ctr=[r for r in out if r not in high]
    hits=lambda v: bool(v['high_native_exact'])
    new=sum(hits(r['raised']) and not hits(r['stock']) for r in high)
    lost=sum(hits(r['stock']) and not hits(r['raised']) for r in high)
    fail=lambda v: v['eligible_legal_feed'] and not v['legal_delivery']
    bad=sum(fail(r['raised']) and not fail(r['stock']) for r in out)
    tallies={k:{side:dict(assigned=len(group),legal_feeds=sum(r[side]['eligible_legal_feed'] for r in group),
                  legal_deliveries=sum(r[side]['legal_delivery'] for r in group),
                  actual_exact_high=sum(hits(r[side]) for r in group),
                  any_independent_high=sum(bool(r[side]['other_high_native']) for r in group),
                  fallbacks=sum(r[side]['first_fallback'] for r in group),
                  no_delivery_on_legal_feed=sum(fail(r[side]) for r in group),
                  unique_options_tested=sum(r[side]['ranks_tested'] for r in group),
                  high_candidate_tests={f:sum(r[side]['high_native_trials'][f] for r in group)
                                        for f in ('calls','verified','legal_bounces','cell_certificates')})
               for side in ('stock','raised')}
               for k,group in (('high',high),('controls',ctr))}
    summary=dict(new_exact_high=new,lost_exact_high=lost,extra_far_delivery_failure=bad,
                 all_non_high_events_match=all(r['events_match'] for r in ctr),
                 all_complete_events_match=all(r['events_match'] for r in out),
                 qualified=new>=2 and not bad and all(r['events_match'] for r in ctr),
                 tallies=tallies,by_release=out)
    _write(ROOT/'results.json',summary)
    print({k:v for k,v in summary.items() if k!='by_release'},flush=True)


def diagnose():
    """First four fixed high cases, recomputing old preview scores as shadows."""
    p=checked(); rep=_read(TAPES)
    selected=[c for c in p['cards'] if c['atlas_stratum']=='high_new'][:4]
    old={r['card']['id']:r for r in rep['pairs']}
    rows=[]
    high_kernel()
    with centered(p['ready']), closing(arena(True)) as a:
        for c in selected:
            a.partner.score_audit=[]
            with patch.object(mechanics,'_flight_approx',rank.approximate):
                ran=station.play(a,c,p['shots'][str(c['id'])])
            factual=old[c['id']]['raised']
            for k in ('placements','events','actions'):
                if digest_json(ran[k])!=digest_json(factual[k]):
                    raise ValueError('Non-issued baseline preview changed physical trial')
            rows.append(dict(id=c['id'],same_native_events=True,batches=a.partner.score_audit))
    _write(ROOT/'rank-diagnostic.json',dict(protocol_sha256=_hash(PROTOCOL),first_four_high=rows))
    print(rows,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('seal','run','report','diagnose'))
    {'seal':seal,'run':run,'report':report,'diagnose':diagnose}[ap.parse_args().stage]()
