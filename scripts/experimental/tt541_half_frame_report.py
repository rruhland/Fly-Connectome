"""Verify full TT541 streaks and audit timings without changing the assigned play."""
from collections import Counter
from pathlib import Path

from . import tt541_half_frame_streaks as G, tt537_streak_report as R
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


S=G.S
RESULT=G.ROOT/'results.json'


def specialized(rows):
    p=[q for r in rows for q in r['points']]
    ns=sum(z['half_frame_cpu_ns'] for z in p);support=Counter()
    for z in p:
        if len(z['half_frame_clocks'])!=z['half_frame_support'].get('used',0):
            raise ValueError('Lost half-frame count')
        if any(t%2==0 for t in z['half_frame_clocks']):
            raise ValueError('Altered an observed even frame')
        if z['captures'].get('rendered_1',0) or z['captures'].get('rendered_0',0)!=(len(z['actions'])+1)//2:
            raise ValueError('Changed actual exposure cadence')
        support.update(z['half_frame_support'])
    return dict(support=dict(support), mean_transition_cpu_us=ns/1000./sum(len(z['actions']) for z in p),
                changed_streaks=sum(any(q['half_frame_clocks'] for q in d['points']) for d in rows),
                changed_points=sum(bool(z['half_frame_clocks']) for z in p),cpu_s=ns/1.e9)


def stages(rows):
    def score(group):
        d=R.scores(group)
        d['longest_native_point']=max(len(p['counted_times']) for g in group for p in g['points'])
        d['settlement_reasons']=dict(Counter(p['reason'] for g in group for p in g['points']))
        return d
    return dict(all=score(rows),compact=score(rows[::2]),lateral=score(rows[1::2]),timing=R.timings(rows))


def ledger():
    parent=G.seal();s=_read(G.SENTINEL)
    if s['protocol_sha256']!=_hash(G.PLAN) or s['parent_stock_sha256']!=_hash(Path(s['parent_stock'])):
        raise ValueError('Pass-through baseline archive changed')
    train=G.F.seal()['decks']['train']
    shots=[S.V.original(r)['shot'] for r in train]
    fit={digest_json({k:v for k,v in shot.items() if k!='id'}) for shot in shots}
    if fit.intersection(parent['exact_physical_fingerprints'].values()):
        raise ValueError('TT538 fitting release fingerprint overlaps fresh or reserved launches')
    old=[];new=[];pins={}
    for i in range(len(parent['assessment'])):
        f,a=G.stock_tape(parent,i)
        g=G.path(i);b=_read(g)
        if not a['complete'] or not b['complete'] or b['protocol_sha256']!=_hash(G.PLAN) or b['stock_sentinel_sha256']!=_hash(G.SENTINEL):
            raise ValueError('Missing complete measured returned streak')
        if b['role']!='learned' or b['index']!=i:
            raise ValueError('Streak not registered at this slot')
        S.match.verify_stream(b,parent,i)
        pins.update({str(f):_hash(f),str(g):_hash(g)})
        old.append(a);new.append(b)
    roles={'stock':stages(old),'learned':stages(new)}
    pair=R.pair(old,new);dif=pair['delta']
    def diffs(group):
        return dict(delta=group,gains=sum(v>0 for v in group),losses=sum(v<0 for v in group),ties=group.count(0))
    slices={'full':diffs(dif),'compact':diffs(dif[::2]),'lateral':diffs(dif[1::2])}
    A,B=[roles[r] for r in ('stock','learned')]
    gates=dict(median=B['all']['median']>A['all']['median'],
               more_gains=pair['wins']>pair['losses'],five=B['all']['at_least_5']>=A['all']['at_least_5'],
               both_width_medians=all(B[w]['median']>=A[w]['median'] for w in ('compact','lateral')))
    ret=dict(gates=gates,earned=all(gates.values()))
    out=dict(plan_sha256=_hash(G.PLAN),native_stock_verified=True,stock_sentinel_sha256=_hash(G.SENTINEL),
             source_hashes=pins,roles=roles,paired=pair,paired_width=slices,retention=ret,
             learned_compute={k:specialized(r) for k,r in [('all',new),('compact',new[::2]),('lateral',new[1::2])]},
             timing_note='Original TT537 process and wall timing paths. Commands and native work differ after first physical split. '
                         'Observed timings characterize each actual workload, not fixed same-clock performance or hardware deadlines.')
    _write(RESULT,out)
    for role,z in roles.items():
        print(role, {k: {p:v[p] for p in ('median','zeros','at_least_5','legal','far_powered','best')} for k,v in z.items() if k!='timing'},
              'timing',z['timing']['mean_ms'],flush=True)
    print(slices,ret,flush=True)
    return out


if __name__=='__main__':
    ledger()
