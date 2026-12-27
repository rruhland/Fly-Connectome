"""Recount pitch turns at the write and next receipt in CL1688/89/92."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import branch_rates_screen as first, late_credit_screen as second
from . import response_drive_screen as third
from .response_drive import ROOT,src,ref,fit,run,film
from .cross_axis import STEP


def total(x):
    # Count per axis from the first difference. A direction change relative
    # to the last material step is rapid if the prior turn was <=3 reads ago.
    n = 0
    for v in (np.diff(x,axis=0)*30).T:
        idx = np.flatnonzero(abs(v)>3)
        switches = idx[1:][v[idx[:-1]]*v[idx[1:]]<0]
        n += int((np.diff(switches)<=3).sum())
    return n


def replay(study,play,files):
    path = study.ROOT/'screen.json.gz'
    files.extend([path,Path(study.__file__)])
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert src.pins(list(map(Path,data['pins'])))==data['pins']
    if study is second:
        w = np.stack([json.loads((study.ROOT/f'{k}.json').read_bytes())['weights'] for k in study.KINDS])
    else:
        names = fit.MODES if study is first else third.study.MODES
        w = {k:np.array(json.loads((study.ROOT/f'{k}.json').read_bytes())['weights']) for k in names}
    inputs = third.study.streams(files) if study is third else ((k,film.histories(files,k)) for k in film.PANELS)
    out = {}
    for panel,histories in inputs:
        rows = data['rows'][panel]
        totals = np.zeros((len(study.MODES),3),int)
        i = 0
        for history in histories:
            bank = run.start(len(study.MODES))
            for e in history:
                assert rows[i]['seed']==e['r']['seed']
                u,q = study.commands(play,e,bank,w)
                if e['frames']:
                    t,k = e['r']['start'],e['stop']
                    old = [total(a[t-1:k]) for a in q]
                    assert old==rows[i]['turns']
                    receipt = [total(a[t:k+1]) for a in q]
                    issued = [total(a[t-1:k,1:4]*STEP) for a in u]
                    totals += np.stack((old,receipt,issued),axis=1)
                i += 1
        assert i==24
        out[panel] = dict(zip(study.MODES,totals.tolist(),strict=True))
    out['all'] = {k:np.sum([t[k] for t in out.values()],axis=0).tolist() for k in study.MODES}
    return out


def main():
    files = [Path(__file__),*run.sources()]
    with run.runtime() as play:
        tests = {k:replay(s,play,files) for k,s in zip(('1688','1689','1692'),(first,second,third))}
    for k,v in tests.items():
        print(k,v['all'])
    with (ROOT/'motion.json').open('x') as f:
        json.dump(dict(stats=tests,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
