"""CL1383. Verify body variation, public motor and complete camera replay."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import group_play as run, short_follow_score as old, flight_credit_score as results
from .group_play import ROOT
from .short_follow_score import panel,body,sim,report
from .elbow_play_score import cycle,STEP,FIT

ACTUATOR = Path(__file__).with_name('group_actuator.cjs')
verify = panel.verify


def mechanical(rows,alternate):
    tape = [t for r in rows for t in r['warm']+r['idle']+r['prefix']['prep']+r['trace']]
    commands = np.array([t['issued'] for t in tape])
    response = json.loads(subprocess.check_output(['node',cycle.PLANT,'alternate' if alternate else 'original'],
                           input=json.dumps(commands.tolist())+'\n',text=True))
    jitter = np.subtract(response['plus' if rows[0]['sign']==1 else 'minus'],response['quiet'])
    actual = np.array([t['measured'] for t in tape])-jitter
    curves = json.loads(FIT.read_text())['fits']['elbow']
    lag = run.LAGS[rows[0]['group']] if 'group' in rows[0] else run.LAGS[(rows[0]['seed']-run.FIRST)//9]
    gains = [np.r_[np.interp(np.arange(1,9)-lag,np.arange(10),np.r_[0,c]),c[-1]] for c in curves]
    expected = cycle.curve(commands[:,1:4],alternate,gains)
    np.testing.assert_allclose(actual[:,1:4],expected,rtol=0.,atol=STEP/2+1.e-8)
    np.testing.assert_allclose(actual[:,[0,4]],np.array(response['quiet'])[:,[0,4]],rtol=0.,atol=1.e-9)


def check(rows,g,policy):
    model = run.policy()['motor']
    make = old.fit.make
    def adjusted(_):
        def evaluate(w,h,ratio,speed,a,*args):
            theta = run.fit.effective(np.array(model['one']+model['common']),a)
            return make(dict(one=theta,pair=theta))(w,h,ratio,speed,a,*args)
        return evaluate
    with patch.object(old.fit,'make',make if run.MODE=='previous' else adjusted):
        body.check(rows,g,policy)


def worker(job):
    name,g = job
    with patch.dict(os.environ,CL1383_LAG=str(run.LAGS[g])):
        return verify(job)


def audit(name):
    model = run.fit.source.run.MODEL if name=='previous' else run.MODEL
    with (patch.object(body,'run',run),
          patch.multiple(panel,run=run,ROOT=ROOT,check=check,fit=run,verify=worker),
          patch.multiple(panel.ref.parent,ACTUATOR=ACTUATOR,mechanical=mechanical),
          patch.object(old.fit,'MODEL',model),patch.object(old.fit.fit,'MODEL',model)):
        panel.audit(name)


def main():
    sources = [run.fit.ROOT/'results.json',run.fit.source.run.ROOT/'results.json']
    files = {Path(__file__),ROOT/'PROTOCOL.md',ACTUATOR,*sources,
             *(Path(k) for f in sources for k in json.loads(f.read_text())['pins'])}
    traces,waits,groups = {},{},{}
    cpu = 0.
    for name in run.MODES:
        p = ROOT/name/'audit.json'
        if not p.exists():
            audit(name)
        data = json.loads(p.read_text())
        files.add(p)
        for path,digest in data['pins'].items():
            assert sha256(Path(path).read_bytes()).hexdigest()==digest
            files.add(Path(path))
        cpu += data['cpu']
        groups[name] = [dict(r,role=name) for r in data['records']]
        waits[name] = data['waits']
        with patch.object(run,'MODE',name):
            traces.update({(name,t['seed']):t for g in range(4) for t in sim.play.read(run.path(g))})
    start = process_time()
    for g in range(4):
        seed = run.FIRST+9*g
        a = traces['online',seed]
        assert a==traces['initial',seed]
        b = traces['previous',seed]
        assert all(a[k]==b[k] for k in ('prefix','warm','idle','cue','x'))
        for s,t in zip(a['trace'],b['trace'],strict=True):
            assert s['obs']==t['obs'] and s['encoder']==t['encoder']
            if s['issued']!=t['issued']:
                break
    earlier = report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in stats.items():
        rows = groups[name]
        s['rooms'] = [results.base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:results.base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['weak'] = results.base.count([r for r in rows if r['level']==min(run.LEVEL)])
        s['body'] = [next((t['choice']['body'] for t in traces[name,r['seed']]['trace'] if t['choice']),None) for r in rows]
        print(name,s['all'],[r['hits'] for r in s['rooms']],s['sustained'],flush=True)
    contrasts = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                 for k in run.MODES if k!='online'}
    d = dict(groups=groups,statistics=stats,contrasts=contrasts,waits=waits,cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
