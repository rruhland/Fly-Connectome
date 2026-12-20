"""CL693. Verify the learning history, transfers, complete games and changes."""
from pathlib import Path
from time import process_time
import sys
from . import conditional_return as job,evidence_games_score as audit
from .conditional_return import ROOT,STATE,N,ROLES,live,digest,worker


def report():
    sys.setrecursionlimit(6000)
    t = process_time()
    files = {Path(__file__),Path(job.__file__),STATE}
    state = worker._read(STATE)
    assert {k:v for k,v in state.items() if k!='cpu'}==job.acquire()
    games,cpu = audit.verify(ROOT,ROLES,live,files,N,job.test.ALLOCATION)
    for data in games.values():
        audit.proof.count(data,'carry')
        assert set(state['ids']).isdisjoint(p['card']['id'] for g in data for p in g['points'])
    result = audit.assess(games,'conditional')
    changed = result['summary']['conditional']
    baseline = result['summary']['baseline']
    retained = (changed['total']>=.8*baseline['total'] and changed['zeros']<=baseline['zeros']
                and changed['median']>=baseline['median'])
    tests = result['contrasts']
    passed = retained and all(tests[k]['delta']>=2 and min(tests[k]['halves'])>=0 and
                              tests[k]['without_best']>0 for k in ('raw','minimum'))
    print(retained,passed)
    worker._write(ROOT/'results.json',dict(**result,retained=bool(retained),passed=bool(passed),
        cpu=cpu+state['cpu']+process_time()-t,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
