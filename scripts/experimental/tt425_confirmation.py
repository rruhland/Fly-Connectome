"""Confirm the carried readout on fresh balanced starts and check harder mixed retention."""
import sys
from unittest.mock import patch

import numpy as np

from . import tt420_replication as mixed, tt425_carried_history as run
from .tt4_transfer_trial import _hash, _read, _write

ROOT=run.ROOT/'confirmation'
PLAN=ROOT/'protocol.json'
FINAL=run.ROOT/(run.BLOCKS[-1]+'-readout.npz')


def assign():
    if PLAN.exists():
        return _read(PLAN)
    ROOT.mkdir(exist_ok=True,parents=True)
    pool=run.assay.center.mixed.h.old.base.low.pool
    raw=pool.measured_launches(run.assay.G.FEEDS)
    _,_,used,denied,bounds,_=pool.reference.candidate_pool()
    for path in run.assay.G.manifests(before=426):
        for r in run.assay.G.fresh.records(_read(path)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):
                denied.add(i)
            used.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    rng=np.random.default_rng(9251203)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in used:
            pass
        used.add(s)
        return s
    candidates=rng.permutation([i for i in pool.eligible(raw,denied,bounds) if i%16==14])
    lo,hi=run.assay.center.core.BOUNDS[0]
    cards=[]; counts=[0]*4
    for i in map(int,candidates):
        c=dict(pool.card(i,'full',len(cards),seed()),opening='random',profile='reach',reply_seed=seed())
        x=run.assay.wider.wider.STOCK_DRAW(c,0)[0]
        g=int(np.clip(4*(x-lo)/(hi-lo),0,3))
        if counts[g]==10:
            continue
        cards.append(c)
        counts[g]+=1
        if len(cards)==40:
            break
    if min(counts)!=10:
        raise ValueError('Incomplete independent assignments')
    path=ROOT/'assessment-plan.json'
    _write(path,dict(assessment=cards,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cards},cap=run.assay.G.CAP))
    plan=dict(source=_hash(run.assay.wider.MODEL),decks={'assessment':_hash(path)},before=_hash(run.base.MODEL),after=_hash(FINAL),
              decision='Forty fresh stock wider starts, ten per quartile of requested opening x. Both policies frozen, '
                       'all starts retained. Separately evaluate final controller on all 24 previously reported TT423 mixed starts.')
    _write(PLAN,plan)
    return plan


def play(role):
    p=assign()
    path=run.base.MODEL if role=='entry' else FINAL
    if _hash(path)!=p['before' if role=='entry' else 'after']:
        raise ValueError('Changed model')
    with patch.object(run.assay,'ROOT',ROOT), patch.object(run.assay,'enroll',lambda:p), patch.object(run.assay,'Trim',lambda _:run.base.Pupil(path)):
        return run.assay.run('assessment',role,None)


def broad():
    p=assign()
    if _hash(FINAL)!=p['after']:
        raise ValueError('Changed carried model')
    folder=ROOT/'mixed'
    folder.mkdir(exist_ok=True)
    deck=mixed.seal()
    actor=run.base.Pupil(FINAL)
    runner=mixed.original.old_study.direct_center.center.direct
    dest=folder/'trained.json.gz'
    if dest.exists() and any(r['tt386']['policy_sha256']!=actor.policy_hash for r in _read(dest)['rows']):
        raise ValueError('Changed mixed readout')
    with (patch.object(mixed,'ROOT',folder), mixed.assigned(deck),patch.object(mixed.MP,'play',runner.play(actor)),
          patch.object(mixed.MP,'DeepField',lambda *a,**kw:None),patch.object(mixed.G,'ContinuePlayer',runner.Checkpoint)):
        runner.benchmark.play(mixed.original.SOURCE,dest,'mixed')
    prior_tape=run.base.ROOT/'mixed/history.json.gz'
    grades={}
    for k,f in [('entry',prior_tape),('trained',dest)]:
        tape=mixed.L.h.finished(f,mixed.N)
        if tape['cards']!=deck['decks']['wide']['assessment'] or any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in tape['rows']):
            raise ValueError('Changed teacher or assignment')
        g=mixed.summary([mixed.ledger(c,r) for c,r in zip(tape['cards'],tape['rows'],strict=True)])
        grades[k]={a:g[a] for a in ('total','median','at_least_five','own')}
    _write(folder/'results.json',grades)


def report():
    p=assign()
    roles={};points={}
    for tag in ('entry','trained'):
        tape=_read(ROOT/('assessment-'+tag+'.json.gz'))
        if len(tape['rows'])!=40 or tape['cards']!=_read(ROOT/'assessment-plan.json')['assessment']:
            raise ValueError('Incomplete confirmation')
        if any(r['planner'] or r['searches'] or r['tt386']['candidate_rollouts'] or r['tt386']['policy_sha256'] != p['before' if tag=='entry' else 'after'] for r in tape['rows']):
            raise ValueError('Changed assessment controller')
        with patch.object(run.assay.center,'central_draw',run.assay.wider.wider.STOCK_DRAW):
            m=run.assay.wider.recovery.grading.metrics(tape)[0]
        roles[tag]={i:m[i] for i in ('total','median','maximum','at_least_five','at_least_ten','zero','phase','terminal','score')}
        # Bin actual measured incoming positions through the common receiving plane.
        bins=[dict(offers=0,legal=0) for _ in range(5)]
        for r in m['full']:
            for receipt in r['tape_receipts']:
                if 'incoming_sha256' not in receipt:
                    continue
                line=receipt.get('receive_line')
                j=int(np.searchsorted([-.15,0.,.15],line['xyz'][0])) if line else 4
                bins[j]['offers']+=1
                bins[j]['legal']+=int(receipt['grade']=='paid')
        roles[tag]['receive_x_bins']=dict(edges_m=[-.15,0.,.15],increasing_bins=bins[:4],unmeasured=bins[4])
        points[tag]=np.array(m['score'])[:,0]
    dif=points['trained']-points['entry']
    means=np.random.default_rng(425).choice(dif,(10000,len(dif)),replace=True).mean(1)
    result=dict(roles=roles, improved=int(sum(dif>0)),shortened=int(sum(dif<0)),tied=int(sum(dif==0)),
                mean_difference=float(dif.mean()),paired_bootstrap95=np.quantile(means,[.025,.975]).tolist())
    _write(ROOT/'results.json',result)
    print([(k,v['total'],v['median'],v['at_least_five'],v['zero']) for k,v in roles.items()])


if __name__=='__main__':
    stage=sys.argv[1]
    if stage in ('entry','trained'):
        play(stage)
    else:
        {'assign':assign,'broad':broad,'report':report}[stage]()
