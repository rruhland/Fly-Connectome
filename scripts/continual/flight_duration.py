"""CL1042. Acquire a fractional flight-time correction from delayed video only."""
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import seen_contact as vision,changing_clock as target,pending_lift as study
from .camera_carry_score import load,score,sim

ROOT = Path('artifacts/cl1042_flight_duration')
NAMES = ('raw','frozen','cold','carry')


def forecasts(trace):
    for j,v in enumerate(trace):
        a,e = v['readout'],v['effect']
        if not a or v['stopped']:
            continue
        cue = bool(e['cue']) if e['n'] else bool(v['opening'])
        ordinal = e['n']+1+int(cue)
        yield j,ordinal,cue,a['h']


def lessons(trace,delay,gravity):
    # Public clocks start at zero, a half second before the nominal offer.
    if not any(t['obs']['allowed'] for t in trace):
        return {}
    packets = [(j/30,t['obs']['samples']) for j,t in enumerate(trace)]
    labels = vision.lows(packets,gravity,delay)
    result = {}
    for j,n,cue,h in forecasts(trace):
        if n>len(labels):
            continue
        t = labels[n-1]['time']
        if t is not None and t>j/30 and abs(30*t-j-h)<=2:
            result[j] = (h,30*t-j-h)
    return result


def stats(examples):
    return (sum(x*x for x,y in examples),sum(x*y for x,y in examples))


def slope(model):
    xx,xy = model
    return xy/xx if xx else 0.


def evaluate(groups,source,gravity):
    records = []
    for g,rows in enumerate(groups):
        prior = [v/len(groups) for v in source]
        cold = [0.,0.]
        for r in rows:
            trace = r['trace']
            learn = lessons(trace,r['delay_ms']/1000,gravity)
            if r['level'] is None:
                assert not learn
                continue
            slopes = dict(raw=0.,frozen=slope(source),cold=slope(cold),carry=slope(prior))
            # Simulator events used for evaluation only.
            contacts = r['contacts']
            first = study.choices(trace)
            for j,n,cue,h in forecasts(trace):
                actual = 30*contacts[n-1]['time']+15-j if n<=len(contacts) else None
                errors = {k:1000*(h*(1+v)-actual)/30 for k,v in slopes.items()} if actual is not None else {}
                records.append(dict(g=g,seed=r['seed'],level=r['level'],flex=r['flex'],offer=r['offer'],
                                    j=j,n=n,cue=cue,stage=first.get(j),h=h,slopes=slopes,errors=errors,
                                    used=j in learn,discrepancy=learn[j][1] if j in learn else None))
            delta = stats(list(learn.values()))
            for model in (cold,prior):
                for i,d in enumerate(delta):
                    model[i] += d
    return records


def grade(rows):
    parts = {}
    def group(seq):
        valid = [v for v in seq if v['errors']]
        return dict(n=len(seq),valid=len(valid),learn=sum(v['used'] for v in seq),
                    false=sum(v['used'] and not v['errors'] for v in seq),
                    mae={k:mean(abs(v['errors'][k]) for v in valid) for k in NAMES} if valid else {})
    later = [v for v in rows if v['offer']]
    for k in ('cue','confirmed'):
        v = [r for r in later if r['stage']==k]
        parts[k] = dict(full=group(v),low=group([r for r in v if r['level']==.74 and r['flex']]),
                        sessions=[group([r for r in v if r['g']==g]) for g in range(4)])
    parts.update(first=group([r for r in rows if not r['offer']]),all=group(later),
                 ordinal=[group([r for r in later if min(r['n'],5)==i]) for i in range(2,6)])
    scores = [parts[k][cell]['mae'] for k in ('cue','confirmed') for cell in ('full','low')]
    passed = [k for k in NAMES[1:] if all(a[k]<(1 if i%2 else .8)*a['raw'] for i,a in enumerate(scores))]
    prefer = [k for k in passed if all(a[k]<a['frozen'] for a in scores[::2])]
    return dict(parts=parts,passed=passed,prefer=prefer)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(vision.__file__),vision.GRAVITY}
    for m in (target.source,study):
        parent = load(m.ROOT/'results.json',files)
        files.update(map(Path,parent['pins']))
    gravity = -json.loads(vision.GRAVITY.read_text())['symmetric'][0][3]
    source = [r for g in range(4) for r in sim.play.read(target.source.path(g)) if r['role']=='nearest']
    examples = [v for r in source for v in lessons(r['trace'],.05,gravity).values()]
    prior = stats(examples)
    groups = [[r for r in sim.play.read(target.path(g)) if r['role']=='startup'] for g in range(4)]
    rows = evaluate(groups,prior,gravity)
    result = dict(grade(rows),source=prior,examples=len(examples),slope=slope(prior),rows=rows,
                  cpu=process_time()-start,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(len(examples),prior,slope(prior),result['passed'],result['prefer'],result['cpu'])
    for k,v in result['parts'].items():
        print(k,v if k not in ('cue','confirmed') else (v['full'],v['low']))


if __name__=='__main__':
    main()
