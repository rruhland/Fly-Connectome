"""CL1478. Independently recover the onset and reissue every timing choice."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import motion_onset as trial, queue_change_score as stream
from .queue_change_score import prior,earlier


def first_change(u,q):
    # Scalar projection onto the initial issued direction, in counts.
    unit = np.pi/2048
    size = np.linalg.norm(u)/unit
    if size<4:
        return None
    projected = np.rint(q/unit)
    distances = (projected[1:]-projected[0])@u/(unit*size)
    indices = np.flatnonzero(distances>=max(3.,.35*size))
    return int(indices[0]) if indices.size else None


def debit_at(mode,cam,queue,lag,k):
    return dict(unchanged=0,diagnostic=cam+queue).get(mode,cam+lag)


def audit(games,mode,reset=('local',),debit_for=debit_at):
    delays = trial.stream.SCHEDULE
    rows = []
    count = lag = 0
    with patch.multiple(trial.timed,MODES=trial.MODES,Rally=trial.Rally):
        orders = list(earlier.issued(games,mode,delays))
    orders = iter(orders)
    for i,(g,(cam,queue)) in enumerate(zip(games,delays,strict=True)):
        offset = 0
        for p in g['points']:
            target = next(orders)
            q = np.array([x[2][:5] for x in p['obs']])
            for r in g['requests']:
                j = r['tick']-offset
                if not 0<=j<len(q):
                    continue
                assert j+4<len(q)
                rev = r['revision']
                assert rev['age']==cam
                if mode in reset:
                    count = lag = 0
                for k,suffix in ((0,''),(4,'4')):
                    if k:
                        change = first_change(target[j+1]-target[j],q[j:j+5])
                        if change is not None:
                            lag = change
                            count += 1
                    debit = debit_for(mode,cam,queue,lag,k)
                    assert (rev['body'+suffix],rev['writes'+suffix],rev['deduct'+suffix])==(lag,count,debit)
                    rows.append([i,r['tick']+k,k,queue,lag,debit-cam])
            offset += len(q)
    assert next(orders,None) is None
    return rows


def screening(files):
    # Earlier development histories. A queued target at t is visible to
    # the auditor as an applied reference at t+queue, checked in CL1476/77.
    all_rows = []
    for root,changes in ((trial.timed.ROOT,[(2,2)]*trial.bench.N),
                         (trial.stream.ROOT,trial.stream.SCHEDULE)):
        for i,mode in enumerate(trial.timed.MODES):
            path = root/mode/f'live-{i}.json.gz'
            files.add(path)
            for g,(_,d) in zip(prior._read(path)['games'],changes,strict=True):
                offset = 0
                for p in g['points']:
                    q = np.array([x[2][:5] for x in p['obs']])
                    ref = np.array([x[3][:5] for x in p['obs']])
                    for r in g['requests']:
                        j = r['tick']-offset
                        if 0<=j<len(q):
                            u = ref[j+d+1]-ref[j+d]
                            label = first_change(u,q[j:j+5])
                            all_rows.append([root.name,mode,p['card']['id'],r['tick'],d,label])
                    offset += len(q)
    return dict(n=len(all_rows),errors=[r for r in all_rows if r[-1]!=r[-2]])


def main():
    start = process_time()
    src = trial.stream.ROOT/'results.json'
    files = stream.sources()|{Path(__file__),Path(trial.__file__),src}
    screen = screening(files)
    print(screen,flush=True)
    stats,details,cpu = {},{},0.
    delays = trial.stream.SCHEDULE
    for i,mode in enumerate(trial.MODES):
        games,c = prior.read(trial.ROOT,mode,i,files,len(delays))
        cpu += c
        s = stats[mode] = prior.notes(games,[lag for lag,_ in delays])
        assert s['ids']==stream.roster()
        d = details[mode] = stream.summary(s,audit(games,mode),delays)
        print(mode,s['scores'],s['total'],d['cue'],d['revision'],flush=True)
    controls = dict(stats,carry=prior._read(src)['stats']['carry'])
    pairs = {k:prior.compare(stats['retain'],v) for k,v in controls.items() if k!='retain'}
    pairs['local_unchanged'] = prior.compare(stats['local'],stats['unchanged'])
    pairs['local_diagnostic'] = prior.compare(stats['local'],stats['diagnostic'])
    prior.save(trial.ROOT,files,cpu+process_time()-start,stats=stats,details=details,
               comparisons=pairs,screen=screen)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main()
