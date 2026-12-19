"""CL612. Translate lateral predictions into pan choices at a public deadline."""
from pathlib import Path
from time import process_time
import sys
import json
import numpy as np
from . import public_lead as trial, rival_track_score as source
from .public_lead import ROOT,vision,digest,eye

ROLES = ('ball','combined','shuffle','opposite')


def report():
    start = process_time()
    hard = vision.ROOT.parent/'cl608_joint_lead/results.json'
    files = {Path(__file__),Path(trial.__file__),Path(source.__file__),ROOT/'PROTOCOL.md',hard,
             Path(source.old.__file__),vision.ROOT/'results.json'}
    special = {tuple(v['key']) for v in json.loads(hard.read_text())['rows']}
    bank,_ = source.read(files)
    cpu = 0.
    captures = {}
    for i in range(4):
        path = ROOT/f'part-{i}.json.gz'
        files.add(path)
        raw = vision.roster.worker._read(path)
        assert all(digest(k)==v for k,v in raw['pins'].items())
        cpu += raw['cpu']
        for row in raw['rows']:
            key = tuple(row['key'])
            assert key not in captures
            captures[key] = row
    rows = []
    for p,targets in trial.samples(files):
        for r in targets:
            key = r['key']
            data = captures.pop(key)
            seq = data.pop('seq')
            assert data==dict(r,key=list(key))
            t = r['deadline']
            decisions = {k:None for k in ROLES}
            visible = False
            if t is not None:
                assert tuple(s['t'] for s in seq)==vision.exposures(t+8)
                prior = [x for _,x,*_ in p['obs'][:t+1] if x is not None]
                x = np.array(prior[-1][:6])
                ball = np.r_[x,x-np.array(prior[max(0,len(prior)-5)][:6])]
                visual = eye.features([s['pixels'] for s in seq])
                visible = visual is not None
                known = [v for v in bank if v['uid']!=key[1]]
                estimates = source.forecasts(known,dict(ball=ball,visual=visual))
                decisions = dict(zip(ROLES,[bool(y[0]>0) for y in estimates]+[bool(x[0]<0)],strict=True))
            correct = {k:v==r['sign'] for k,v in decisions.items()}
            rows.append(dict(**data,special=key in special,decisions=decisions,correct=correct,visible=visible))
    assert not captures and len(rows)==76
    def stats(group):
        return dict(n=len(group),cancelled=sum(v['deadline'] is None for v in group),
                    visible=sum(v['visible'] for v in group),
                    **{k:sum(v['correct'][k] for v in group) for k in ROLES})
    summary = dict(all=stats(rows),low=stats([r for r in rows if r['low']]),
                   hard=stats([r for r in rows if r['special'] and not r['low']]))
    passed = (summary['all']['combined']>max(summary['all'][k] for k in ROLES if k!='combined') and
              min(summary[k]['combined'] for k in ('low','hard'))>=4)
    result = dict(rows=rows,summary=summary,passed=passed,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    print(summary,passed,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
