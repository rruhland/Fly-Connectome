"""CL1476. Independent lag reconstruction and matched legal opening motions."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np
from . import timed_intercept as trial, table_queue_score as prior

ROOT = trial.ROOT


def issued(games,mode,delays):
    # Regenerate requested references before transport. The final pending
    # writes of a point never appear in that point's applied action log.
    bench = trial.bench
    with (patch.multiple(bench,DELAYS=dict.fromkeys(trial.MODES,(0,0))),
          bench.context(trial.Rally)):
        actor = bench.game.player(None,mode)
        for i,(g,(camera,queue)) in enumerate(zip(games,delays,strict=True)):
            actor.channel = bench.Delivery(camera,queue)
            actor.begin((-1,1)[i%2])
            for p in g['points']:
                actor.point()
                rows = []
                for (receipt,x,q,r),expected in zip(p['obs'],p['actions'],strict=True):
                    u = actor.step(receipt,x,np.array(q),np.array(r))
                    assert u.tolist()==expected[:5]
                    rows.append(actor.player.latest)
                history = np.asarray(rows)
                applied = np.asarray([row[3] for row in p['obs']])
                np.testing.assert_array_equal(history[:len(rows)-queue],applied[queue:])
                yield history
            assert actor.requests==g['requests']


def decisions(games,mode,delays):
    """Audit the shift on the pre-transport sequence, including the unexecuted tail."""
    orders = issued(games,mode,delays)
    costs = np.zeros(5)
    n = 0
    output = []
    for i,(g,(camera,queue)) in enumerate(zip(games,delays,strict=True)):
        starts = {r['tick']:r['revision'] for r in g['requests']}
        offset = 0
        for p in g['points']:
            q = np.asarray([t[2] for t in p['obs']])
            q = np.round(q/(np.pi/2048))*(np.pi/2048)
            ref = next(orders)
            increments = np.diff(ref,axis=0,prepend=ref[:1])
            begin = 0
            for j in range(len(ref)):
                tick = offset+j
                if tick in starts and mode=='restart':
                    begin = j
                    n = 0
                    costs[:] = 0.
                if j>begin:
                    u = increments[np.maximum(begin,j-np.arange(5))].copy()
                    u[np.arange(5)>=j-begin] = 0
                    if abs(u).max()>=trial.UNIT:
                        costs *= .75
                        costs += np.sum((u-(q[j]-q[j-1]))**2,axis=1)
                        n += 1
                for lag,suffix in ((0,''),(4,'4')):
                    if tick-lag not in starts:
                        continue
                    rec = starts[tick-lag]
                    body = int(np.argmin(costs))
                    assert rec['body'+suffix]==body and rec['writes'+suffix]==n,(mode,i,tick,suffix,rec['body'+suffix],body,rec['writes'+suffix],n)
                    assert rec['age']==camera
                    used = rec['deduct'+suffix]-camera
                    assert used==dict(image=0,informed=2).get(mode,body)
                    output.append([i,tick,lag,queue,body,used])
            offset += len(q)
        assert sum(r[0]==i for r in output)==2*len(starts)
    assert next(orders,None) is None
    return output


def match(games,native):
    # The native reference is a diagnostic. Never used for action choice.
    rows = []
    for g,r in zip(games,native,strict=True):
        p,q = g['points'][0],r['points'][0]
        assert p['card']==q['card']
        hit = q['placements']['delivered'][0]['near_contact']
        if hit is None:
            continue
        j = hit['step']-1
        if j>=len(p['obs']):
            continue
        def delta(k):
            return np.subtract(p['obs'][k][2],q['obs'][k][2])
        now = delta(j)
        motion = (now-delta(j-2))*30
        rows.append(dict(id=p['card']['id'],tick=j,rad=float(np.linalg.norm(now)),
                         rate=float(np.linalg.norm(motion)),legal=g['returns']>0))
    return rows


def main():
    start = process_time()
    src = trial.bench.ROOT/'results.json'
    files = prior.sources()|{src,Path(__file__),Path(trial.__file__)}
    series,details,cpu = {},{},0.
    times = [(2,2)]*trial.bench.N
    for i,(role,(lag,_)) in enumerate(trial.bench.DELAYS.items()):
        g,_ = prior.read(trial.bench.ROOT,role,i,files,len(times))
        if role=='native':
            native = g
        series[role] = prior.notes(g,[lag]*len(g))
        details[role] = dict(match=match(g,native))
    for i,mode in enumerate(trial.MODES):
        games,c = prior.read(ROOT,mode,i,files,len(times))
        cpu += c
        s = series[mode] = prior.notes(games,[2]*len(games))
        rows = decisions(games,mode,times)
        details[mode] = dict(decisions=rows,match=match(games,native))
        print(mode,s['scores'],s['total'],[sum(row[4]==2 and row[2]==k for row in rows) for k in [0,4]])
    contrasts = {mode:prior.compare(series[mode],series['combined']) for mode in trial.MODES}
    contrasts['persistence'] = prior.compare(series['carry'],series['restart'])
    prior.save(ROOT,files,cpu+process_time()-start,stats=series,details=details,comparisons=contrasts)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main()
