"""CL1616. Check command histories and summarize release agreement at onset."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path

from . import ready_gate_play as play


def check(row, observed):
    assert row['seed']==observed['seed'] and row['offer']==observed['offer']
    trace, history = row['trace'], observed['history']
    assert len(trace)==observed['commands']
    assert history and len(history)<=len(trace)
    onset = next((t['obs']['now'] for t in trace if t['issued']!=row['prefix']['origin']),None)
    assert onset==observed['start']
    assert (onset is None)==(row['level'] is None)
    assert all(t['started']==(onset is not None and t['obs']['now']>=onset) for t in trace)
    previous = -float('inf')
    for record, step in zip(history,trace):
        assert record['read']==step['obs']['now']
        assert onset is None or record['read']<=onset
        stamps = [m['stamp'] for m in record['marks']]
        assert record['side']==len(stamps)
        assert stamps==[t for t,_ in step['obs']['frames']]
        for stamp in stamps:
            assert previous<stamp<=record['read']
            previous = stamp
    last = history[-1]
    if 'release' in last:
        assert last['release'] in [m['stamp'] for m in last['marks']]
        assert observed['release']==last['read']
        assert observed['locked'] is not None and observed['locked']<=last['read']
        outcome = 'unmatched' if onset is None else 'earlier' if last['read']<onset else 'same'
    else:
        assert observed['release'] is None
        assert 'changed' in last or (last['read']==(trace[-1]['obs']['now'] if onset is None else onset))
        outcome = 'neither' if onset is None else 'absent'
    assert observed['outcome']==outcome
    for key,answer in [('blade','acquired'),('locked','locked'),('changed','changed')]:
        assert observed[answer]==next((t['read'] for t in history if t.get(key)),None)
    assert all(not t.get('changed') and 'release' not in t for t in history[:-1])
    later = row['contacts'][1:]
    assert observed['powered']==next((i for i,h in enumerate(later)
                                     if h['speed']<=.05 or h['rise']<.045),len(later))


def aggregate(rows):
    """Report the baseline results only, partitioned by detector coverage."""
    times = [round(1000*(r['start']-r['release'])) for r in rows
             if r['outcome'] in ('earlier','same')]
    latest = [r['history'][-1] for r in rows]
    return dict(n=len(rows),acquired=sum(r['acquired'] is not None for r in rows),
                locked=sum(r['locked'] is not None for r in rows),
                changed=dict(Counter(t['reason'] for t in latest if 'reason' in t)),
                outcomes=dict(Counter(r['outcome'] for r in rows)),lead_ms=times,
                cue=dict(Counter(t['cue'] for t in latest if 'release' in t)),
                grip_checks=sum(t.get('checks',0) for t in latest),
                vetoes=dict(Counter(v for t in latest for v in t.get('vetoes',[]))),
                baseline_hits=sum(r['powered'] for r in rows),
                corroborated_hits=sum(r['powered'] for r in rows if r['release'] is not None))


def score():
    path = play.ROOT/'results.json'
    result = json.loads(path.read_bytes())
    for source,digest in result['pins'].items():
        assert sha256(Path(source).read_bytes()).hexdigest()==digest
    groups = result['panels']
    assert groups
    assert [(p['room'],p['clock']) for p in groups]==[
        (g,k) for k in ('locked','uniform') for g in range(4)][:len(groups)]
    for panel in groups:
        source = play.study.path(panel['room'],panel['clock'])
        reference = json.loads(gzip.decompress(source.read_bytes()))
        assert panel['sha256']==sha256(play.packed(reference)).hexdigest()
        assert [r['offer'] for r in reference]==[0,1,8]
        for row,obs in zip(reference,panel['rows'],strict=True):
            check(row,obs)
            check(row,obs['fixed'])
    summary = {}
    for clock in ('locked','uniform','both'):
        observations = [r for p in groups if clock in ('both',p['clock']) for r in p['rows']]
        summary[clock] = dict(commands=sum(r['commands'] for r in observations))
        for key in ('primary','fixed'):
            rows = [r['fixed'] if key=='fixed' else r for r in observations]
            summary[clock][key] = {
                name:aggregate([r for r in rows if r['offer']==j])
                for j,name in [(0,'first'),(1,'second'),(8,'held')]}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in (path,Path(__file__))}
    return dict(pins=pins,summary=summary)


if __name__=='__main__':
    output = score()
    file = play.ROOT/'summary.json'
    if file.exists():
        assert json.loads(file.read_bytes())==output
    else:
        with file.open('x') as stream:
            json.dump(output,stream,indent=2,allow_nan=False)
            stream.write('\n')
    print(json.dumps(output['summary']['both'],indent=2))
