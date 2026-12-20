"""CL654. Audit donor prefixes and complete native outcomes after the exchange."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import exchange_play as swap,interleaved_play_score as prior
from .exchange_play import fork,live,ROOT,ROLES,OFFSET,N,job
from .memory_fork import audit


def report():
    start = process_time()
    scoring = audit.audit
    files = scoring.sources(ROOT)|{Path(m.__file__) for m in (swap,prior,fork,audit,job)}
    old = {k:swap.reference(k,files) for k in ROLES}
    first = [fork.first(g,h) for g,h in zip(*(v[:OFFSET] for v in old.values()),strict=True)]
    assert not any(first[:-1]) and first[-1]['age']==2
    assert all(first[-1]['leg']==v[OFFSET-1]['returns'] for v in old.values())
    rows = {}
    cpu = 0.
    for i,k in enumerate(ROLES):
        donor = old[ROLES[1-i]]
        def count(games,role):
            assert role==k
            prior.count(games,donor[OFFSET-1]['history'])
        with patch.object(live,'N',N),patch.object(scoring.old,'count',count):
            games,cost = scoring.verify(ROOT,k,i,files)
        cpu += cost
        assert not audit.deferrals(games)
        changes = []
        for j,g in enumerate(games):
            h = donor[j+OFFSET]
            delta = fork.first(g,h)
            if delta is None:
                assert all(p['obs']==q['obs'] and p['events']==q['events']
                           for p,q in zip(g['points'],h['points'],strict=True))
                assert g['history']==h['history']
            changes.append(delta)
        rows[k] = dict(scores=[g['returns'] for g in games],vs_donor=changes,
                       initial=donor[OFFSET-1]['history'],final=games[-1]['history'])
        print(k,rows[k])
    passed = all(not any(v['vs_donor'][:2]) for v in rows.values()) and (
        rows['twice']['scores'][2]>=4 and rows['carry']['scores'][2]==2)
    scoring.save(ROOT,files,start,cpu,rows=rows,passed=passed,first=first[-1])


if __name__=='__main__':
    report()
