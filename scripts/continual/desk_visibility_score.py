"""CL1140. Score matched wall changes and audit pre-release information."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

from . import desk_visibility as run,onset_forecast as onset
from .desk_visibility import ROOT,ROLES,old
from .exit_memory_score import baseline,sim,matched,base,stats,inspect
from .changed_ball_score import continuous,quiet,flight,parent


def diagnostic(row):
    frames = row['visibility']
    previous = None
    repeats = 0
    last = None
    for d,f in zip(row['detections'],frames,strict=True):
        gate = d['gate']
        assert f['stamp']==gate['stamp']<=f['read']==gate['read']
        if previous:
            assert f['stamp']>previous['stamp'] and f['read']>=previous['read']
        if f['wrist'] is not None:
            assert f['wrist']<=f['read']
            if previous and f['wrist']==previous['wrist']:
                repeats += 1
        if f['renewed']:
            last = f
        if gate['evidence']:
            break
        previous = f
    clock = onset.Clock(row['wrist_ms']-row['delay_ms'])
    record = onset.inspect(row,clock)
    snapshot = frames[9]
    assert snapshot['read']<0
    record.update(warning=snapshot['valid']!=[True,True],at=snapshot['read'],repeats=repeats,
                  lock=last,valid=last['valid'] if last else [],contacts=len(row['contacts']))
    return record


def verify(g):
    start = process_time()
    adapter = SimpleNamespace(path=run.path,source=run.desk.source,setup=lambda:run.setup(g))
    dense = continuous.dense
    def carry(history,arms):
        # CL1072 reserves "original" for a resetting model. Here all three
        # environments use the same unbroken model from CL1136 zero.
        return dense([dict(r,role='zero') for r in history],arms)
    blade = quiet.audit.blade
    def capture(world):
        return dict(blade(world),windows=quiet.windows(world))
    with (patch.multiple(continuous,run=adapter,ROLES=ROLES,dense=carry),
          patch.object(flight,'inputs',parent.inputs),patch.object(quiet.audit,'blade',capture)):
        records,writes,_ = continuous.verify(g)
    rows = sim.play.read(run.path(g))
    zero = [r for r in sim.play.read(old.path(g)) if r['role']=='zero']
    signals,receipts = {},{}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        signals[k] = []
        with patch.object(old.old.old,'restore',old.pooled):
            receipts[k] = baseline.audit(history,g,'shared')
        for sample,ref in zip(history,zero,strict=True):
            if k=='original':
                assert dict(sample,role='zero',visibility=None)==dict(ref,visibility=None)
            assert all(sample[f]==ref[f] for f in ('seed','offer','warm','level','angle','mode','sign'))
            inspect([sample],'first',[sample])
            signals[k].append(diagnostic(sample))
    for k,r,h in records:
        if h is None:
            assert not (r['allowed'] or r['wrote'])
        j = 8 if h is None else r['offer']
        phase = 'original' if j==0 else 'changed' if j<=4 else 'return' if j<=7 else 'held'
        r.update(role=k,receipt=receipts[k][r['seed']],event=phase,category=phase)
    return records,writes,signals,process_time()-start


def summarize(rows):
    v = [r for r in rows if not r['held']]
    denied = [r for r in v if r['stage']!='started']
    missing = [r for r in denied if r['stage']=='missing_flank']
    return dict(stages=dict(Counter(r['stage'] for r in v)),
                warnings=[r['seed'] for r in denied if r['warning']],
                false=[r['seed'] for r in v if r['stage']=='started' and r['warning']],
                held_warnings=sum(r['held'] and r['warning'] for r in rows),
                held_starts=sum(r['held'] and r['stage']=='started' for r in rows),
                invalid_lock=sum(r['valid']!=[True,True] for r in missing),
                latest=max(r['at'] for r in rows),denied=denied)


def check(k,c,s):
    m = c['motion']
    return dict(starts=s[k]['all']['misses']<s['original']['all']['misses'],
                hits=all(c['changes'][f]['net']>0 for f in ('second','active')),
                retained=not c['changes']['second']['losses'],
                ready=set(s[k]['sustained'])<=set(s['original']['sustained']),
                smooth=all(m[k][f]<=1.1*m['original'][f] for f in ('fast','jerk')))


def main():
    start = process_time()
    earlier = old.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(onset.__file__),Path(onset.evidence.__file__),
             ROOT/'PROTOCOL.md',earlier,*map(Path,json.loads(earlier.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    groups,waits,signals = ({k:[] for k in ROLES} for _ in range(3))
    holds,traces,updates,cpu = [],{},[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,visual,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for k in ROLES:
                signals[k].extend(visual[k])
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            updates.append(writes)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),phases=baseline.phases(v)) for k,v in groups.items()}
    contrasts = {k:matched.contrast(k,'original',groups,traces,waits) for k in ROLES[1:]}
    checks = {k:check(k,c,scores) for k,c in contrasts.items()}
    visibility = {k:summarize(v) for k,v in signals.items()}
    passed = all(v['starts'] for v in checks.values()) and any(all(v.values()) for v in checks.values())
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,checks=checks,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
        print(k,{f:v for f,v in visibility[k].items() if f!='denied'})
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
