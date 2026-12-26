"""CL1156. Evaluate archived follow-through estimates on unseen later activations."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import hold_forecast as run

ROOT = Path('artifacts/cl1156_hold_forecast')


def score(report):
    rows = report['rows']
    summary = run.summary(rows)
    keys = [c['id'] for c in report['coverage'] if not c['training']]
    by_id = {k:run.summary([r for r in rows if r['id']==k]) for k in keys}
    # Equal weight per contributing activation, keeping overlapping windows together.
    omit = {}
    for mode in summary['scores']:
        if mode=='online':
            continue
        omit[mode] = {}
        for f in ('brier','mae'):
            delta = [r['scores'][mode][f]-r['scores']['online'][f] for r in by_id.values() if r['n']]
            omit[mode][f] = mean(sorted(delta)[:-1])
    return dict(summary=summary,by_id=by_id,omit=omit,passed=all(x>0 for v in omit.values() for x in v.values()))


def main():
    start = process_time()
    source = run.recorded()
    trials = list(run.read(StringIO(source)))
    assert [int(k) for k,_ in trials]==list(range(41,59))
    result = run.replay(trials,10)
    assert len(result['rows'])==37
    # Independently check eligibility from held-target suffixes and recorded endpoints.
    refs = {}
    for k,tape in trials[10:]:
        for j in range(4,len(tape)):
            if len({t[1] for t in tape[j-4:j]})==1:
                refs[k,tape[j-3][0]] = max(abs(x-y) for t in tape[j-2:j+1]
                                            for x,y in zip(tape[j-3][2],t[2]))
    for r in result['rows']:
        assert refs.pop((r['id'],r['at']))==r['travel']
    assert not refs
    # Translate reference and encoder zero together on each axis.
    def shift(q):
        return tuple(v+s for v,s in zip(q,(8.,-3.,12.)))
    other = run.replay([(k,[(t,shift(u),shift(q)) for t,u,q in tape]) for k,tape in trials],10)
    changes = []
    for a,b in zip(result['rows'],other['rows'],strict=True):
        assert a['actual']==b['actual']
        if abs(a['forecast']['online']['probability']-b['forecast']['online']['probability'])>1e-10:
            changes.append([a['id'],a['at']])
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__)}
    output = dict(**result,**score(result),translation_changes=changes,
                  source=run.SOURCE,digest=sha256(source.encode()).hexdigest(),
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(output,allow_nan=False)+'\n')
    print(output['summary'],output['omit'],changes,output['cpu'])


if __name__=='__main__':
    main()
