"""CL1062. Match active play with and without the short movement sample."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import sample_games as run,body_games_score as prior,opening_sample_score as probe
from .sample_games import live,sample,ROLES,ROOT,worker
from .body_games_score import compare,digest


def contrast(a,b,games,ref):
    cmp = compare(games,ref)
    passed = (a['total']>b['total'] and a['median']>=b['median'] and a['zeros']<=b['zeros']
              and cmp['without_best']>0)
    return dict(passed=passed,**{k:v for k,v in cmp.items() if k!='passed'})


def main():
    start = process_time()
    previous = worker._read(live.ROOT/'results.json')
    with patch.object(prior,'ROOT',ROOT):
        prior.main()
    d = worker._read(ROOT/'results.json')
    files = {Path(__file__),Path(prior.__file__),Path(probe.__file__),live.ROOT/'results.json'}
    files.update(map(Path,previous['pins']))
    for src in (previous,d):
        assert all(digest(f)==v for f,v in src['pins'].items())
    checks = [r for r in worker._read(sample.ROOT/'results.json')['rows'] if r['scheduled']]
    contrasts,actual = {},{}
    for i,k in enumerate(ROLES):
        paths = [root/k/f'live-{i}.json.gz' for root in (ROOT,live.ROOT)]
        files.update(paths)
        a,b = map(worker._read,paths)
        actual[k] = a['games']
        for g,h,trace,check in zip(a['games'],b['games'],a['traces'],checks,strict=True):
            assert g['points'][0]['card']==h['points'][0]['card']
            if k in ('fixed','reset') or not check['i']:
                ref = 'bank' if k in ('fixed','carry') else 'current'
                np.testing.assert_allclose(trace[0][0][1],check['pred'][ref],atol=1.e-14,rtol=0.)
        contrasts[k] = contrast(d['summaries'][k],previous['summaries'][k],a['games'],b['games'])
    fixed = contrast(d['summaries']['fixed'],d['summaries']['reset'],actual['fixed'],actual['reset'])
    d.update(fixed=fixed,baseline=contrasts)
    d['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    d['cpu'] += process_time()-start
    worker._write(ROOT/'results.json',d)
    print('Fixed vs reset',fixed['passed'],fixed['delta'],fixed['without_best'])
    print('With vs without',[(k,v['passed'],v['delta'],v['without_best']) for k,v in contrasts.items()])
    print(d['cpu'])


if __name__=='__main__':
    main()
