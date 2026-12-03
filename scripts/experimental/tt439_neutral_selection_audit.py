"""How biased is TT437's terminal-only zero-arm evidence for ordinary G5 competence?"""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt439_branchless_revision as t
from .tt4_transfer_trial import _hash,_read,_write

FILES=(t.old.ROOT/'panel-seed.json.gz',t.old.ROOT/'confirmation'/'central-seed.json.gz',
       t.old.ROOT/'confirmation'/'wider-seed.json.gz')
DEST=t.ROOT/'archive-neutral-selection.json'


def correspond(row):
    o=row['placements']['delivered'];s=row['observations']; result=[]
    for j,p in enumerate(o):
        near=p['near_contact'];f=p['far_contact'];bounce=p['near_bounce'];leg=p['leg']
        end=min(o[j+1]['far_contact']['time'] if j+1<len(o) else float('inf'),
                near['time'] if near else bounce['time']+.4)
        a=next((q for q in s if f['time']<=q['tick']*t.MP.DT<end and q['tick']*t.MP.DT<=bounce['time']+.27),None)
        if a is None:continue
        result.append(dict(release=row['id'],leg=leg,terminal=j==len(o)-1,paid=bool(p['near_landed']),
                           powered=bool(p['near_landed'] and j+1<len(o)),touched=bool(near),cue=a['tick'],key=a['key']))
    return result


def run():
    old=[];source_stats=[]
    for q in FILES:
        if not q.exists():continue
        source=_read(q)
        if '/confirmation/' in str(q):
            label=q.name.split('-')[0]; orig=_read(q.parent/'protocol.json')['decks'][label]
            if len(source)!=len(orig['assessment']):raise ValueError('Use wholly completed earlier records, not emerging scores')
        a=[p for r in source for p in correspond(r)]
        source_stats.append(dict(path=str(q),sha256=_hash(q),full=len(source),
                                 real=sum(len(r['placements']['delivered']) for r in source),registered=len(a),
                                 paid=sum(s['paid'] for s in a),powered=sum(s['powered'] for s in a)))
        old.extend(dict(source=q.name,**s) for s in a)
    ids=np.array([r['release'] for r in old]);k=np.asarray([r['key'] for r in old]);z=np.asarray([r['paid'] for r in old]);a=np.array([r['powered'] for r in old])
    _,j=np.unique(ids,return_inverse=True)
    info=[]
    for q in [v for v in t.examples()['cases'] if v['option']==0]:
        w=t.kernel(k,np.asarray(q['key']))
        # Count strongest compatible cases from an old release without letting
        # many strokes from one long game overwhelm it.
        mass=np.bincount(j,weights=w)
        w/=np.maximum(1.,mass[j]);win=np.argsort(-w,kind='stable')[:10]
        info.append(dict(history_terminal_leg=q['source_leg'],terminal_probe_zero_paid=q['legal'],
                  ordinary_registered_count=len(old),local_mass=float(w.sum()),
                  release_adjusted_neutral_paid=float(w@z/w.sum()), release_adjusted_neutral_powered=float(w@a/w.sum()),
                  effective_receipts=float(w.sum()**2/(w@w)),
                  nearest_actual_outcomes=[dict(release=int(ids[i]),paid=bool(z[i]),powered=bool(a[i]),
                        weight=float(w[i]),which=old[i]['source'],leg=old[i]['leg']) for i in win]))
    d=dict(schema='tt439-selected-terminal-vs-unselected-prior-g5',prior=_hash(t.PRIOR),source_runs=source_stats,
           older_launch_count=len(set(ids)),neutral=dict(count=len(old),paid=int(z.sum()),powered=int(a.sum())),
           matched_prior_targets=info,scope='Only older complete G5-alone traces and the matched public cue. '
           'No TT439 held or practice scores, no new choice, no learner intervention, no translated target.')
    _write(DEST,d)
    print(d['older_launch_count'],d['neutral'],[(r['history_terminal_leg'],r['release_adjusted_neutral_paid'],
                 r['release_adjusted_neutral_powered']) for r in info],flush=True)


if __name__=='__main__':run()
