"""CL1669. Apply earlier compatible ages to the next CL1664 lift comparison."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import subprocess

import numpy as np

from . import gap_curvature_score as score, grant_clock_band as band
from .gap_curvature_score import study, model, ROOT

RESULT = ROOT/'coverage.json'
AGES = set(map(int,model.AGES))


def surviving(past, failures=0):
    return sorted(age for age in AGES if sum(age not in s for s in past)<=failures)


def ranges(ids):
    return [[g[0],g[-1]] for _,sub in groupby(enumerate(ids),lambda item:item[0]-item[1])
            for g in [[x[1] for x in sub]]]


def union(parts):
    if not parts or None in parts:
        return None
    return [min(s[0] for s in parts),max(s[1] for s in parts)]


def compare(row, ages, history, current):
    small,large = band.motion.shifts(row,0)
    forecast = union([band.bounds(history,small-d,large-d,'lift') for d in ages])
    at = row['raw'][0]
    actual = union([band.bounds([current],at-d,at-d,'lift') for d in ages])
    return dict(ages=ranges(ages),forecast=forecast,actual=actual,
                predicted=band.classify(forecast,'lift'),observed=band.classify(actual,'lift'))


def verify(times,gaps,trace):
    """Construct two airborne trajectories with indistinguishable interior samples."""
    t = np.asarray(times)
    gravity = 4905.*((t-t.mean())*.001)**2
    # Choose separate heights and velocities to absorb the affine mismatch.
    lifts = np.interp(t[None,:]-np.array([10.,70.])[:,None],*trace)
    unknown = lifts-model.residual(t,lifts)
    ball = 130.-gravity+unknown
    assert np.max(abs(model.residual(t,ball+gravity)))<1.e-9
    visible = ball-lifts
    shared = visible.mean(0)
    tol = model.rms(visible-shared)
    assert abs(tol[0]-tol[1])<1.e-9
    for signal,age in zip(visible,(10,70),strict=True):
        loss,_ = model.fit(times,signal/20.,trace)
        assert model.best(loss['nominal'])==age
    data,_ = model.fit(times,gaps,trace)
    return float(tol[0]),data['nominal']


def compute():
    base = json.loads(gzip.decompress(score.RESULT.read_bytes()))
    assert all(sha256(Path(p).read_bytes()).hexdigest()==v for p,v in base['pins'].items())
    original = json.loads(gzip.decompress(study.ARCHIVE.read_bytes()))
    assert all(sha256(Path(p).read_bytes()).hexdigest()==v for p,v in original['pins'].items())
    desk = base['groups']['desk'][0]
    traces = list(score.desk({}))
    rows,history,past = [],[],[]
    costs = {}
    for row,case,(key,p,motion,_) in zip(desk['rows'],original['rows']['desk'],traces,strict=True):
        assert row['seed']==key==case['seed']
        if history:
            rows.append(dict(seed=key,base=compare(case,sorted(AGES),history,motion),
                    strict=compare(case,surviving(past),history,motion),
                    one=compare(case,surviving(past,1),history,motion)))
        history.append(motion)
        if 'local' in row:
            gaps = [m.gap for m in p if m.kept and m.stamp in row['times']]
            tol,costs[key] = verify(row['times'],gaps,motion)
            assert abs(tol-row['witness']['tolerance'])<1.e-8
            past.append(row['plausible'])
    total = sum(costs.values())
    assert model.best(total)==desk['final']['pooled']['nominal']
    leave = {str(key):model.best(total-v) for key,v in costs.items()}
    files = [score.RESULT,study.ARCHIVE,Path(__file__),Path(band.__file__),Path(band.motion.__file__),
             ROOT/'COVERAGE.md']
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(rows=rows,omit=leave,all=ranges(surviving(past)),one=ranges(surviving(past,1)),pins=pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    data = compute()
    cpu = study.view.cpu.cpu()
    if args.record:
        with RESULT.open('x') as f:
            json.dump(dict(data,cpu=cpu),f,allow_nan=False)
            f.write('\n')
    else:
        saved = json.loads(RESULT.read_bytes())
        del saved['cpu']
        assert data==saved
    print(data['omit'],data['all'],data['one'],cpu)


if __name__=='__main__':
    main()
