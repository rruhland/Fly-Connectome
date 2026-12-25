"""CL1092. Conditional opportunity among speed- and time-matched prefixes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import resource
from statistics import median
import subprocess
from time import process_time
from . import cycle_reach as base
from .position_response import digest

ROOT = Path('artifacts/cl1092_travel_pairs')
SCRIPT = Path(__file__).with_suffix('.cjs')
OLD = base.ROOT/'results.json'


def probe(g):
    start = process_time()
    data = {r['seed']:r for r in json.loads(OLD.read_text())['rows'] if r['g']==g and 'choices' in r}
    _,_,packet = base.prefix(g)
    del packet['commands']
    packet.update(patterns=base.patterns()[0],choices={s:r['choices'][0] for s,r in data.items()})
    rows = json.loads(subprocess.check_output(['node',SCRIPT],input=json.dumps(packet),text=True))
    for r in rows:
        a,b = data[r['seed']]['choices'][:2]
        win = [j for p in r['prefixes'] for j in p['wins']]
        all_ids = win+[j for p in r['prefixes'] for j in p['losses']]
        assert sorted(all_ids)==a and sorted(win)==b
    use = resource.getrusage(resource.RUSAGE_CHILDREN)
    return rows,process_time()-start+use.ru_utime+use.ru_stime


def compare(group):
    yes = [p for p in group if p['wins']]
    no = [p for p in group if not p['wins']]
    if not yes or not no:
        return None
    out = dict(yes=len(yes),no=len(no),changes={},best={})
    for f in ('travel','speed','rise','time','radius'):
        out['changes'][f] = median(p[f] for p in yes)-median(p[f] for p in no)
        out['best'][f] = max(p[f] for p in yes)>=max(p[f] for p in no)
    matches = [a['travel']-b['travel'] for a in yes for b in no
               if abs(a['speed']-b['speed'])<=20 and abs(a['rise']-b['rise'])<=5
               and abs(a['time']-b['time'])<=20]
    out.update(n=len(matches),delta=median(matches) if matches else None,
               larger=sum(d>0 for d in matches),same=matches.count(0))
    return out


def main():
    start = process_time()
    files = {Path(__file__),SCRIPT,OLD,ROOT/'PROTOCOL.md',*map(Path,json.loads(OLD.read_text())['pins'])}
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(groups,[])
    summary = {r['seed']:compare(r['prefixes']) for r in rows if any(p['wins'] for p in r['prefixes'])}
    d = dict(summary=summary,rows=rows,cpu=sum(cpu)+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'],sum(len(r['prefixes']) for r in rows))
    for k,r in summary.items():
        print(k,r['yes'],r['no'],r['n'],r['delta'],r['changes']['travel'],r['best'])


if __name__=='__main__':
    main()
