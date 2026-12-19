"""CL613. Audit both forecast and action labels against the historical study."""
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import posture_sign as job,public_lead_score as prior
from .posture_sign import ROOT,pan,rotary
from .public_lead_score import source,trial,vision,digest,eye


def report():
    begin = process_time()
    base = trial.ROOT/'results.json'
    files = {base,ROOT/'PROTOCOL.md',Path(__file__),rotary.MODEL}
    files.update(Path(v.__file__) for v in (rotary,job,job.teacher,prior,source,source.old,trial,vision,eye))
    last = json.loads(base.read_text())
    assert all(digest(k)==v for k,v in last['pins'].items())
    saved = {tuple(r['key']):r for r in last['rows']}
    delta = job.offsets(rotary.Arm())
    wins = []
    for i in range(4):
        for _,p,cmd in vision.roster.points(i,files):
            for a in vision.ready_set.observed(p,cmd):
                if a['won']:
                    assert a['goal'][2]<0
                    wins.append(pan(delta,float(a['side'])-.5,False)==(a['goal'][0]>0))
    bank,_ = source.read(files)
    captures = {}
    for i in range(4):
        path = trial.ROOT/f'part-{i}.json.gz'
        files.add(path)
        for r in vision.roster.worker._read(path)['rows']:
            captures[tuple(r['key'])] = r
    rows = []
    for p,targets in trial.samples(files):
        for r in targets:
            k = r['key']
            old = saved.pop(k)
            seq = captures.pop(k)['seq']
            t = r['deadline']
            late = p['obs'][r['first']][1][0]
            use = dict(ball=None,combined=None,shuffle=None,folded=None,known=None,
                       opposite=old['decisions']['opposite'],late=pan(delta,late,r['low']))
            if t is not None:
                track = [x for _,x,*_ in p['obs'][:t+1] if x is not None]
                x = np.array(track[-1][:6])
                ball = np.r_[x,x-np.array(track[max(0,len(track)-5)][:6])]
                visual = eye.features([s['pixels'] for s in seq])
                values = source.forecasts([v for v in bank if v['uid']!=k[1]],dict(ball=ball,visual=visual))
                for name,y in zip(prior.ROLES[:-1],values,strict=True):
                    assert (y[0]>0)==old['decisions'][name]
                    use[name] = pan(delta,y[0],y[1]<-.7)
                use.update(folded=pan(delta,values[1][0],False),known=pan(delta,values[1][0],r['low']))
            rows.append(dict(key=k,low=r['low'],hard=old['special'] and not r['low'],
                             truth=r['sign'],choices=use))
    assert len(rows)==76 and len(wins)==97 and not saved and not captures
    def count(group):
        return {k:sum(r['choices'][k]==r['truth'] for r in group) for k in rows[0]['choices']}
    all_scores = count(rows)
    summary = dict(all=all_scores,**{k:count([r for r in rows if r[k]]) for k in ('low','hard')})
    passed = (all_scores['combined']>max(all_scores[k] for k in ('opposite','ball','shuffle','folded'))
              and min(summary[k]['combined'] for k in ('low','hard'))>=4)
    result = dict(rows=rows,summary=summary,passed=passed,delta=delta,folded_matches=int(sum(wins)),
                  cpu=process_time()-begin,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    print(delta,sum(wins),summary,passed)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
