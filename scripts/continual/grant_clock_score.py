"""CL1664. Public retained marks for prediction. Raw marks and physics for audit."""
import argparse
import csv
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess

from . import grant_clock as clock, return_view as view, arc_belief
from .grant_clock import TICK, Position

ROOT = Path('artifacts/cl1664_grant_clock')
ARCHIVE = ROOT/'results.json.gz'
SIM = dict(even=view.STREAMS['even'], locked=view.STREAMS['locked'],
           mixed='cl1570_settle_credit/base-', switch='cl1652_gap_transfer/carry-')
DESK = view.lens.DESK
REF = DESK.split(':')[0]
HISTORY = (DESK, *(REF+':scripts/'+name+'.py' for name in (
    'bouncing/attempt','continual/bounce_rebound8','continual/bounce_stroke8')))
SHIFT = (-.5, .5)


def accepted(ratio):
    return ratio is not None and .65 < ratio < 1.45


def positions(marks, mask):
    points = [Position(p.frame, p.read, p.gap, ok and view.good(p))
              for p,ok in zip(marks, mask, strict=True) if p.read >= 0]
    assert all(a.stamp < b.stamp and a.read <= b.read for a,b in zip(points, points[1:]))
    truth = view.lens.landmarks([p for p in marks if p.read >= 0])
    lows = clock.labels(points, accepted=False)
    assert (truth is None) == (lows[1] is None)
    if truth:
        assert lows == (truth['first_ms'], truth['second_ms'])
    return points


def desk(public):
    traces = view.real(public)
    raw = {}
    for name in HISTORY:
        b = subprocess.check_output(['git','show',name])
        digest = sha256(b).hexdigest()
        assert public.setdefault(name,digest) == digest
        if name == DESK:
            for row in csv.DictReader(b.decode().splitlines()):
                raw.setdefault(int(row['id']), []).append(row)
    for key, marks in traces.items():
        rows = raw[key]
        # Retained is a batch-level field. Check size and point per exposure too.
        mask = [r['retained']=='1' and r['point']=='1' and accepted(float(r['ball_radius_ratio'] or 0))
                for r in rows]
        j,_ = arc_belief.anchor(marks)
        def oversized(r):
            return float(r['ball_radius_ratio'] or 0) >= 1.45
        early = [r for r in rows if 0 <= float(r['read_ms']) <= 150 and oversized(r)]
        anchor = dict(read=marks[j].read, ratio=float(rows[j]['ball_radius_ratio']),
                      retained=int(rows[j]['retained']), point=int(rows[j]['point']),
                      early_large=len(early), early_points=sum(int(r['point']) for r in early),
                      early_cleared=sum(r['retained']=='0' for r in early))
        yield positions(marks,mask), dict(seed=key, anchor=anchor)


def simulated(group):
    for r in group:
        if r['level'] is None:
            continue
        row = dict(seed=r['seed'])
        marks, start = view.frames(r)
        if not marks:
            yield [], row
            continue
        held = []
        for d in r['detections']:
            if d['gate']['read'] >= start or len(held) == 5:
                break
            if d['ball'] and d['face']:
                held.append(d['ball'][2])
            else:
                held.clear()
        assert len(held) == 5
        scale = median(held)
        mask = [bool(d['ball'] and accepted(d['ball'][2]/scale)) for d in r['detections']]
        command = next(t for t in r['trace'] if t['choice'])
        assert abs(command['obs']['now'] - start) < 1.e-8
        row['horizon'] = command['choice']['originalH'] * TICK
        # These fields go only to the grader. Neither is available to the clock.
        if len(r['contacts']) > 1:
            second = r['contacts'][1]['time']
            stop = next((t['obs']['now'] for t in r['trace'] if t['stopped']), float('inf'))
            row.update(contact=(second-start)*1000, pre_expiry=second < stop)
        yield positions(marks,mask), row


def perturb(points, delta):
    """Challenge the retained activation center, leaving the trajectory fixed."""
    first = clock.opening(points)
    return [replace(p,gap=p.gap+delta) if p is first else p for p in points]


def predictions(groups):
    rows = []
    for group, offers in enumerate(groups):
        memory = clock.Clock()
        persistent = {d:clock.Clock() for d in SHIFT}
        immune = clock.Clock()
        for offer,(points,meta) in enumerate(offers):
            row = dict(meta, group=group, offer=offer, raw=clock.labels(points,accepted=False),
                       retained=clock.labels(points))
            rows.append(row)
            first = clock.opening(points)
            if first is None:
                continue
            # Seal activation-time answers before considering later exposures.
            a = memory.predict(first)
            extra = clock.followup(points)
            b = memory.predict(first, extra)
            for x,y in zip(a,b,strict=True):
                assert all(x[k]==y[k] for k in ('fixed','mean','frozen','carry','wrong'))
            changed = [replace(p,gap=50.-p.gap) if not p.kept and p.gap is not None else p
                       for p in points]
            f = clock.opening(changed)
            v = clock.followup(changed)
            assert immune.predict(f,v) == b
            immune.finish(f,v,changed)
            row.update(n=memory.count.copy(), gap=first.gap, stamp=first.stamp, forecasts=b,
                       revise=extra.read if extra else None, single=[], persistent=[])
            for d in SHIFT:
                series = perturb(points,d)
                first_d = clock.opening(series)
                row['single'].append(memory.predict(first_d)[1]['carry'])
                row['persistent'].append(persistent[d].predict(first_d)[1]['carry'])
                persistent[d].finish(first_d,extra,series)
            memory.finish(first,extra,points)
            assert vars(immune) == vars(memory)
    return rows


def score(rows, field='raw', i=1):
    use = [r for r in rows if 'forecasts' in r and r[field][i] is not None]
    def stats(seq):
        if not seq:
            return dict(n=0)
        err = {m:[abs(r['forecasts'][i][m]-r[field][i]) for r in seq]
               for m in seq[0]['forecasts'][i]}
        comparisons = {}
        for k in ('frozen','mean'):
            paired = list(zip(err[k],err['carry'],strict=True))
            diff = [u-v for u,v in paired]
            comparisons[k] = dict(wins=sum(d>0 for d in diff), losses=sum(d<0 for d in diff),
                gained=sum(v<=TICK<u for u,v in paired), lost=sum(u<=TICK<v for u,v in paired),
                omit_saving=sum(diff)-max(diff))
        return dict(n=len(seq), mae={k:mean(v) for k,v in err.items()},
                    within={k:sum(d<=TICK for d in v) for k,v in err.items()}, vs=comparisons)
    return dict(all=stats(use), first=stats([r for r in use if not r['offer']]),
                later=stats([r for r in use if r['offer']]))


def timing(rows, *, desk=False, lag=40):
    """Map nominal image stamps to a motion deadline. Simulation has a separate truth."""
    seq = [r for r in rows if 'forecasts' in r and (r['raw'][1] is not None if desk else 'contact' in r)]
    if not seq:
        return dict(n=0)
    target = [r['raw'][1]-lag if desk else r['contact'] for r in seq]
    predictions = {k:[r['forecasts'][1][k]-lag for r in seq] for k in seq[0]['forecasts'][1]}
    if not desk:
        predictions['player'] = [r['horizon'] for r in seq]
    out = {}
    for mode,est in predictions.items():
        at = [(r['revise'] or 0.) if mode in ('pair','updated') else 0. for r in seq]
        err = [abs(t-y) for t,y in zip(target,est,strict=True)]
        lead = [t-a for t,a in zip(target,at,strict=True)]
        out[mode] = dict(mae=mean(err), within=sum(e<=TICK for e in err), median_lead=median(lead),
                         early=sum(t>=4*TICK for t in lead),
                         useful=sum(t>=4*TICK and e<=TICK for t,e in zip(lead,err,strict=True)),
                         optimistic=sum(x<a+4*TICK<=y for x,y,a in zip(target,est,at,strict=True)))
    return dict(n=len(seq), modes=out)


def summary(rows, *, desk=False):
    active = [r for r in rows if 'forecasts' in r]
    use = [r for r in active if r['raw'][1] is not None]
    stress = {}
    for k in ('single','persistent'):
        errors = [[abs(r[k][i]-r['raw'][1]) for i in range(2)] for r in use]
        if errors:
            stress[k] = dict(mae=[mean(x) for x in zip(*errors)], worst_mae=mean(map(max,errors)),
                             robust=sum(max(x)<=TICK for x in errors))
    times = [10,40,70] if desk else [40]
    return dict(offers=len(rows), forecasts=len(active), revised=sum(r['revise'] is not None for r in active),
        raw_pairs=sum(r['raw'][1] is not None for r in rows),
        retained_pairs=sum(r['retained'][1] is not None for r in rows),
        shifted=sum(r['raw'][1] is not None and r['retained'][1] is not None
                    and r['raw'][1] != r['retained'][1] for r in rows),
        available=sum(bool(r.get('pre_expiry')) for r in active), stress=stress,
        first_low=score(rows,i=0), second_low=score(rows), filtered=score(rows,'retained'),
        timing={str(t):timing(rows,desk=desk,lag=t) for t in times})


def compute():
    files = [Path(__file__),Path(clock.__file__),Path(arc_belief.__file__),Path(view.__file__),
             Path(view.lens.__file__),Path(view.cpu.__file__),Path(__file__).with_name('flexible_desk.py'),
             ROOT/'PROTOCOL.md']
    public = {}
    rows = {'desk':predictions([desk(public)])}
    for name,prefix in SIM.items():
        batches = []
        for g in range(4):
            path = ROOT.parent/f'{prefix}{g}.json.gz'
            files.append(path)
            batches.append(simulated(json.loads(gzip.decompress(path.read_bytes()))))
        rows[name] = predictions(batches)
    stats = {k:summary(v,desk=k=='desk') for k,v in rows.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(rows=rows,stats=stats,pins=pins,public=public)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    data = compute()
    value = json.loads(json.dumps(data,allow_nan=False))
    cpu = view.cpu.cpu()
    if args.record:
        with ARCHIVE.open('xb') as f:
            f.write(gzip.compress(json.dumps(dict(value,cpu=cpu),allow_nan=False,
                                             separators=(',',':')).encode(),mtime=0))
    else:
        saved = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
        del saved['cpu']
        assert value == saved
    for name,s in value['stats'].items():
        print(name,s['offers'],s['forecasts'],s['second_low']['later'])
    print('CPU',cpu)


if __name__=='__main__':
    main()
