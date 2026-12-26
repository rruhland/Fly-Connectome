"""Check shaped-response play against the archived mechanics and dense learning."""
from pathlib import Path
import json
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np
from . import elbow_play as run,response_shape as shape,arm_cycle_score as cycle,edge_play_score as parent
from .elbow_play import ROOT,ROLES
from .edge_play_score import original,linear,paired,sim,earlier,prior,base,blend,STEP

ACTUATOR = Path(__file__).with_name('elbow_actuator.cjs')
FIT = shape.ROOT/'results.json'


def mechanical(rows,alternate):
    tape = [t for r in rows for t in r['warm']+r['idle']+r['prefix']['prep']+r['trace']]
    commands = np.array([t['issued'] for t in tape])
    response = json.loads(subprocess.check_output(['node',cycle.PLANT,'alternate' if alternate else 'original'],
                           input=json.dumps(commands.tolist())+'\n',text=True))
    jitter = np.subtract(response['plus' if rows[0]['sign']==1 else 'minus'],response['quiet'])
    actual = np.array([t['measured'] for t in tape])-jitter
    fits = json.loads(FIT.read_text())['fits']
    predicted = cycle.curve(commands[:,1:4],alternate,fits['elbow'])
    np.testing.assert_allclose(actual[:,1:4],predicted,rtol=0.,atol=STEP/2+1.e-8)
    same = [0,1 if not alternate else 2,3,4]
    np.testing.assert_allclose(actual[:,same],np.asarray(response['quiet'])[:,same],rtol=0.,atol=1.e-9)
    assert abs(actual-np.asarray(response['quiet'])).max()>STEP


def verify(g):
    start = process_time()
    with (patch.object(cycle.replay.score.audit,'PLANT',ACTUATOR),
          patch.multiple(original,run=run,ROLES=ROLES),patch.object(prior,'audit',parent.audit),
          patch.object(prior.quiet.audit,'blade',base.geometry),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='balanced']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        mechanical(rows,run.play.job.run.alternate(g))
        parent.audit(rows,g,'shared')
        blend.check([dict(r,role='fresh') for r in rows])
        assert not any(t['started'] for t in rows[-1]['trace'])
        for j,(r,b) in enumerate(zip(rows,ref,strict=True)):
            assert r['seed']==125301+g*9+j and r['level']==run.level(g,j)
            assert all(r[f]==b[f] for f in ('seed','offer','level','angle','release_z','framing'))
            assert [t['issued'] for t in r['warm']]==[t['issued'] for t in b['warm']]
    return (*result[:-1],process_time()-start)


def prediction(rows):
    values = []
    for r in rows:
        before = r['prefix']['prep'][-1]['encoder'][1:4]
        for t in r['trace']:
            if t['started'] and not t['stopped']:
                values.append(np.subtract(t['pred'],np.subtract(t['encoder'],before)))
            before = t['encoder']
    if not values:
        return dict(n=0)
    e = np.array(values)
    return dict(n=len(e),mae=float(abs(e).mean()),axes=abs(e).mean(axis=0).tolist(),
                travel=float(abs(e@shape.LEVER).mean()))


def finish():
    dest = ROOT/'results.json'
    d = json.loads(dest.read_text())
    for k,s in d['statistics'].items():
        src = run if k in ROLES else run.prior
        raw = [r for g in range(4) for r in sim.play.read(src.path(g)) if r['role']==k and r['offer']<8]
        group = d['groups'][k]
        s['exits'] = [r['seed'] for r in group if r['end']=='edge' and r['active'][1:3]==[True,True]]
        s['release'] = {name:dict(base.count([r for r in group if r['offer'] in ids]),
                        error=prediction([r for r in raw if r['offer'] in ids])) for name,ids in
                        dict(first=[0],second=[1],changed=[2,3,4],back=[5,6,7],later=list(range(1,8))).items()}
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


def main():
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),ACTUATOR,FIT,
             Path(cycle.__file__),Path(parent.__file__),ROOT/'PROTOCOL.md',*map(Path,json.loads(FIT.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,dict(balanced=run.prior),'blend')
    finish()


if __name__=='__main__':
    main()
