"""Rebuild actual post-32 motor credit and compare fixed-capacity update rules."""
import argparse
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import tt230_sustained_short_origin as prior
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows, identical
from .tt119_short_experience import bank_model

SHORT=prior.short
COURSE=SHORT.course
MP=SHORT.mpc
ROOT=Path('artifacts/tt239_streaming_coreset')
START=SHORT.LIVE
END=prior.LIVE
OLD=SHORT.ROOT/'after.json.gz'
FINAL=prior.ROOT/'short-final.json.gz'
STREAM=ROOT/'actual-post32.npz'
RECEIPT=ROOT/'history.json'
PLAN=ROOT/'protocol.json'
NUM=768
KNOTS=(0,5,10,15,20)
HISTORY_BLOCKS=(0,12,24,36,48,60,64)
CONTROL_SEED=23929501


def signature(row):
    x,y,z=row
    h=sha256(np.asarray(x,dtype='<f8').tobytes())
    h.update(np.asarray(y,dtype='<f8').tobytes())
    h.update(repr(z).encode())
    return h.hexdigest()


def clock(source):
    with np.load(SHORT.weights(source)) as f:
        return int(f['serial'])


def snapshot(n):
    return START if not n else END if n==64 else END.with_name(f'live-{n:02}.json.gz')


def write_motion(file,rows,age,serial):
    np.savez_compressed(file,states=np.asarray([v[0] for v in rows]),
                       goals=np.asarray([v[1] for v in rows]),
                       tags=np.asarray([repr(v[2]) for v in rows]),age=age,serial=serial)


def read_motion(file):
    from ast import literal_eval
    with np.load(file) as f:
        return list(zip(f['states'],f['goals'],map(literal_eval,f['tags']),strict=True)),f['age'],int(f['serial'])


def verify_stream(rows,age,full,serial,end):
    if len(rows)<NUM or len(rows)!=len(age) or not np.all(age[:NUM]==0):
        raise ValueError('Corrupt credit stream boundary')
    model=bank_model(rows[:NUM],serial)
    counts=[]
    for j,old in enumerate(full['rows'],1):
        n=old['planner'].get('credited_fragments',0)
        if model.priors.digest()!=old['memory']['before']:
            raise ValueError(f'Wrong archived start of full game {32+j}')
        next_=sum(counts)+NUM
        q=rows[next_:next_+n]
        if len(q)!=n or not all(v[2][:2]==('live',serial+j) for v in q) or not np.all(age[next_:next_+n]==j):
            raise ValueError('Credit acquired on an unrelated release or day')
        model.priors.online.extend(q)
        if model.priors.digest()!=old['memory']['after']:
            raise ValueError(f'Actual FIFO reconstruction failed on game {32+j}')
        counts.append(n)
    if NUM+sum(counts)!=len(rows) or not all(identical(a,b) for a,b in zip(model.priors.online,end,strict=True)):
        raise ValueError('Reconstruction did not reproduce the exact terminal FIFO bank')
    return counts


def rebuild():
    full, end, base=_read(END),load_rows(END),load_rows(START)
    if full['cards']!=_read(prior.PLAN)['practice'] or len(full['rows'])!=64 or clock(END)!=clock(START)+64 or len(base)!=NUM:
        raise ValueError('Expected the full chronological short-origin recorded exposure')
    if STREAM.exists():
        r=_read(RECEIPT)
        if r['stream']!=_hash(STREAM):
            raise ValueError('Changed compact actual movement stream')
        rows,age,serial=read_motion(STREAM)
        for p,h in r['committed_sources'].items():
            if _hash(Path(p))!=h:
                raise ValueError('Original completed source changed')
        if r['writes_per_game']!=verify_stream(rows,age,full,serial,end):
            raise ValueError('Wrong compact actual movement stream')
        return rows,age,serial,r
    rows=base.copy();age=[0]*NUM; serial=clock(START); proof=[]
    for lo, hi in zip(HISTORY_BLOCKS[:-1],HISTORY_BLOCKS[1:],strict=True):
        a,b=snapshot(lo),snapshot(hi)
        archived=_read(b)
        if len(archived['rows'])!=hi or archived['cards']!=full['cards'] or archived['rows']!=full['rows'][:hi]:
            raise ValueError('Actual immutable historical snapshot prefix mismatch')
        end_rows=load_rows(b)
        ns=[v['planner'].get('credited_fragments',0) for v in archived['rows'][lo:hi]]
        n=sum(ns); k=NUM-n
        if not 0<k<=NUM or clock(b)!=serial+hi:
            raise ValueError('Snapshot interval does not provide untouched older overlap')
        if not all(identical(v,w) for v,w in zip(rows[-k:],end_rows[:k],strict=True)):
            raise ValueError('Old/new overlap does not match byte-for-byte')
        rows.extend(end_rows[k:]); age.extend(j for j,t in enumerate(ns,lo+1) for _ in range(t))
        proof.append(dict(after_full_point=32+hi,source_receipt=_hash(b),source_bank=_hash(SHORT.weights(b)),
                          newly_earned=n,exact_older_overlap=k))
    counts=verify_stream(rows,np.asarray(age),full,serial,end)
    ROOT.mkdir(exist_ok=True,parents=True)
    write_motion(STREAM,rows,age,serial)
    control=dict(committed_sources={str(f):_hash(f) for f in (START,SHORT.weights(START),END,SHORT.weights(END),prior.PLAN)},
                 interval_sources=proof,stream=_hash(STREAM),exact_serial_from=serial,exact_serial_to=clock(END),
                 slots=NUM,validated_game_boundaries=len(counts),writes_per_game=counts,actually_added=sum(counts),
                 scope='All post32 fragments actually earned by the factual FIFO learner, including later FIFO evictions. '
                       'Alternative reassignment is off-policy. None has acquired these motions through its own physical play.')
    _write(RECEIPT,control)
    print('TT239 reconstructed',len(rows),'rows and',sum(counts),'actual later writes; 64 before/after checkpoints exact.',flush=True)
    return rows,np.asarray(age),serial,control


def descriptor(row):
    cue,goal,tag=row
    # Query's normalization is stock. Relative issued waveform anchored
    # to the same observed q and issued reference component. Use the
    # ordinary angle offsets as the per-axis physical comparison scale.
    ref=cue[6:11]*MP.OPEN_NORM[6:11]+cue[11:16]*MP.OPEN_NORM[11:16]
    path=goal[np.asarray(KNOTS),:5]-ref
    return np.r_[cue,(path/MP.OFFSET/np.sqrt(len(KNOTS))).ravel()]


class CoverageBank:
    """Keep distinct physically issued snippets with no old/new protected slots."""
    def __init__(self,rows):
        self.x=np.asarray([descriptor(r) for r in rows])
        self.at=np.arange(len(rows))
        self.d=cdist(self.x,self.x,'sqeuclidean')
        np.fill_diagonal(self.d,np.inf)

    def offer(self,v,i):
        row=descriptor(v)
        D=cdist(self.x,row[None,:],'sqeuclidean')[:,0]
        u,w=np.unravel_index(self.d.argmin(),self.d.shape)
        if D.min()<=self.d[u,w]:
            return None
        # Tie-break exact redundancies by old age, but protect no member.
        leave=u if self.at[u]<self.at[w] else w
        old=self.at[leave]
        self.at[leave]=i
        self.x[leave]=row
        self.d[leave]=D
        self.d[:,leave]=D
        self.d[leave,leave]=np.inf
        return int(old)

    def indices(self):
        return np.sort(self.at)


def identify_exam():
    old,final=_read(OLD),_read(FINAL)
    if old['cards']!=final['cards'] or old['ready']!=final['ready'] or len(old['rows'])!=16 or len(final['rows'])!=16:
        raise ValueError('The original short-origin ages must have identical full assessments')
    out=[]
    for i,(card,a,b) in enumerate(zip(old['cards'],old['rows'],final['rows'],strict=True)):
        def sig(r):
            return {digest_json([o['far_contact'],o['near_bounce']]):(o['leg'],o['near_landed'],o)
                    for o in r['placements']['delivered']}
        x,y=sig(a),sig(b)
        keys=[k for k in x if k in y]
        first=next((j for j,(q,p) in enumerate(zip(a['actions'],b['actions'])) if q!=p),None)
        paid=[r['score']['learner'] for r in (a,b)]
        shared=[dict(leg=x[k][0],other_leg=y[k][0],legal=[x[k][1],y[k][1]]) for k in keys]
        out.append(dict(i=i,id=card['id'],returns=paid,shared=shared,first=first))
    return out


def build():
    rows,age,serial,verify=rebuild()
    co=CoverageBank(rows[:NUM]); changes=[]
    for i in range(NUM,len(rows)):
        left=co.offer(rows[i],i)
        if left is not None:
            changes.append((left,i))
    kept=co.indices()
    groups=np.where(age==0,0,(age-1)//16+1)
    rng=np.random.default_rng(CONTROL_SEED)
    random=np.sort(np.concatenate([rng.choice(np.where(groups==k)[0],sum(groups[kept]==k),replace=False)
                                   for k in range(5)]))
    X=np.asarray([descriptor(r) for r in rows])
    stats={}
    for name,sel in dict(early=np.arange(NUM),fifo=np.arange(len(rows)-NUM,len(rows)),coreset=kept,age_match=random).items():
        source=[rows[i] for i in sel]
        counts=np.bincount(groups[sel],minlength=5)
        # These are support diagnostics, not validation targets.
        x=X[sel];d=cdist(X,x,'sqeuclidean').min(axis=1)**.5
        ctx=cdist(X[:,:16],x[:,:16],'sqeuclidean').min(axis=1)**.5
        stats[name]=dict(allowed_indices=sel.tolist(),learned_by_age=counts.tolist(),different_rewarded_actions=len({v[2] for v in source}),
                         early=np.quantile(d[:NUM],[.5,.90,.99]).tolist(),later=np.quantile(d[NUM:],[.5,.90,.99]).tolist(),
                         early_context_only=np.quantile(ctx[:NUM],[.5,.90,.99]).tolist(),
                         later_context_only=np.quantile(ctx[NUM:],[.5,.90,.99]).tolist(),
                         bank_digest=bank_model(source,serial).priors.digest())
        if name in ('coreset','age_match'):
            file=ROOT/f'{name}.npz'
            if not file.exists():
                write_motion(file,source,age[sel],serial+64)
            actual, ages, now=read_motion(file)
            if now!=serial+64 or list(ages)!=list(age[sel]) or not all(identical(a,b) for a,b in zip(actual,source,strict=True)):
                raise ValueError('Off-policy bank reconstruction changed')
            stats[name]['bank_npz']=_hash(file)
    exam=identify_exam()
    if stats['early']['bank_digest']!=_read(OLD)['rows'][0]['memory']['before'] or stats['fifo']['bank_digest']!=_read(FINAL)['rows'][0]['memory']['before']:
        raise ValueError('Original archival age32/96 bank does not match exact held actor')
    output=dict(history=_hash(RECEIPT),stream=_hash(STREAM),stats=stats,
                exact_online_evictions=changes,held_factual=exam,
                schema='tt239-fixed-banks-1')
    _write(ROOT/'built.json',output)
    print('TT239 sizes',[(k,v['learned_by_age'],v['different_rewarded_actions'],v['early'][1],v['later'][1])
                         for k,v in stats.items()],flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['build'])
    parser.parse_args()
    build()
