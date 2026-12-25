"""CL1033. Evaluate the causal reach of the final second-contact push."""
from pathlib import Path
from statistics import median
import json
import subprocess
from time import process_time

from . import changing_clock as run,recalled_lesson as old
from .camera_carry_score import load,score,sim

ROOT = Path('artifacts/cl1033_late_push')
SCRIPT = Path(__file__).with_suffix('.cjs')


def session(rows,g,child):
    commands,indices,entries = [],[],[]
    for r in rows:
        if r['level'] is None:
            continue
        trace = r['trace']
        block = old.chain(r)
        offset = len(commands)+len(block)-len(trace)
        commands.extend(block)
        hits = r['contacts']
        started = any(t['started'] for t in trace)
        pair = len(hits)>=3 and all(h['speed']>.05 and h['rise']>=.045 for h in hits[1:3])
        data = dict(g=g,seed=r['seed'],level=r['level'],started=started,pair=pair,checks=[])
        entries.append(data)
        for i,t in enumerate(trace):
            e,a = t['effect'],t['readout']
            if not a or a['h']>1 or e['n']!=1 or e['cue'] or t['stopped']:
                continue
            def delta(j):
                return [x-y for x,y in zip(trace[j]['issued'][1:4],trace[j-1]['issued'][1:4],strict=True)]
            du = delta(i)
            if not any(du):
                continue
            future = [delta(j) for j in range(i+1,min(i+4,len(trace)))]
            lead = hits[1]['time']*30-t['i'] if len(hits)>1 else None
            data['checks'].append(dict(h=a['h'],i=t['i'],du=du,lead=lead,
                reversal=any(sum(x*y for x,y in zip(du,v,strict=True))<0 for v in future)))
            indices.append(offset+i)
    packet = dict(commands=[v['issued'] for v in commands],indices=indices,sign=rows[0]['sign'],
                  alternate=run.play.job.run.alternate(g))
    child.stdin.write(json.dumps(packet)+'\n')
    child.stdin.flush()
    out = json.loads(child.stdout.readline())
    assert [t['measured'] for t in commands]==out['measured']
    for c,e in zip((v for d in entries for v in d['checks']),out['effects'],strict=True):
        c.update(e)
        c['late'] = c['lead'] is not None and c['lead']<(e['at'] or 1.000001)-1.e-9
    return entries


def grade(data):
    def report(rows):
        checks = [c for r in rows for c in r['checks']]
        leads = [c['lead'] for c in checks if c['lead'] is not None]
        return dict(n=len(rows),started=sum(r['started'] for r in rows),covered=sum(bool(r['checks']) for r in rows),
                    events=len(checks),warn=sum(c['event'] for c in checks),
                    late=sum(c['late'] for c in checks),both=sum(c['late'] and c['reversal'] for c in checks),
                    missing=len(checks)-len(leads),lead=median(leads) if leads else None)
    return dict(all=report(data),**{f'{v}_{p}':report([r for r in data if r['started'] and r['pair']==p and r['level']==v])
                                    for v in (.74,.83) for p in (False,True)})


def main():
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),SCRIPT,Path(old.__file__),
             *[SCRIPT.with_name(k+'.cjs') for k in ('recorded_motion','recall_plant','repeat_settling','causal_impact')]}
    results = {}
    with subprocess.Popen(['node',str(SCRIPT)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
        for m,role in ((run.source,'nearest'),(run,'adapt')):
            ref = load(m.ROOT/'results.json',files)
            files.update(map(Path,ref['pins']))
            data = []
            for g in range(4):
                rows = [r for r in sim.play.read(m.path(g)) if r['role']==role]
                data.extend(session(rows,g,child))
            summary = grade(data)
            results[m.ROOT.name] = dict(data=data,summary=summary)
            print(m.ROOT.name,summary,flush=True)
    assert child.returncode==0
    result = dict(results=results,cpu=process_time()-begin,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
