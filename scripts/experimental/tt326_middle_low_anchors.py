"""Index old physically strict middle-low receipts without generating another ball."""
from pathlib import Path

from . import tt326_common_reply as q
from .tt4_transfer_trial import _hash, _read, _write

CENSUS=Path('artifacts/tt309_native_low_census/results.json.gz')
OUT=q.t.ROOT/'middle-low-anchors.json'


def scan():
    facts=_read(CENSUS); groups={}
    for g in facts['identity_groups']:
        for v in g['variants']:
            if v['opening']:
                continue
            a=v['contact_center_xyz']; f=v['flight']; x=f.get('x_range_m')
            good=(v['outcome']=='paid' and a and abs(a[0])<=.25 and -1.55<=a[1]<=-1.40 and a[2]<1 and v['later_powered_reply'])
            missed=(v['outcome']=='no_touch' and f['coverage']=='full_actual_interval' and x and
                    max(abs(z) for z in x)<=.25 and f['max_z_m']<.9995)
            if not good and not missed:continue
            kind='paid_and_answered_at_actual_low_center' if good else 'untouched_complete_actual_low_middle'
            groups.setdefault(kind,{}).setdefault(g['key'],v)
    exact=_read(q.ROOT/'results.json')
    cross=next(v for v in exact['rows'] if v['id']==14113)
    if not cross['exact_actual_next_ball'] or cross['branches'][0]['scored_next'] or not cross['branches'][1]['scored_next']:
        raise ValueError('Expected newly earned middle-low, from identical attained earlier state')
    d=dict(index_source=_hash(CENSUS),intersection='|x| <= 0.25m, center z<1.0m. Full actual miss path '
           'max z <.9995m between y=-1.40 and -1.55, or actual earned below-1m contact inside the same depth '
           'interval with a later powered answer. Paid contact can censor the remaining free path.',
           counts={k:len(v) for k,v in groups.items()},groups={k:list(v.values()) for k,v in groups.items()},
           common_exact_rescue=cross,common_rescue_source=_hash(q.ROOT/'results.json'),
           next_supply='Use independently attained center-route positions and the joint spread of postbounce velocity, '
               'depth and height from natural receipts. One positive anchor and one strict missed sample in the same '
               'positive inner lane are TT297 FIFO 13390/7 and TT287 after 12129/27. Preserve timed reach checks. '
               'Mix negative and positive centers plus genuinely near-zero x rather than sampling only their common '
               '.19-.20 m lane. Validate on disjoint actual ordinary legal feeds drawn early and later; retain '
               'fallbacks, no-feed cases and skipped or censored depth in every denominator.',
           inference='These are fixed diagnostic snapshots, not an estimate of distribution, training performance or '
               'a seed list for held comparison. Reproducing a long rally prefix would select for states the prior '
               'policy could already reach and sustain. It tests a conditional movement change and cannot substitute '
               'for volatile downstream states encountered by a new live learner.')
    _write(OUT,d)
    print('TT326 old strict middle-low anchors',d['counts'],flush=True)


if __name__=='__main__':
    scan()
