"""CL977. Verify all commands, ongoing updates and active-time movement contrasts."""
import json
import math
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import undo_play as run
from .undo_play import scene,job,trial,source,ROOT,MODEL,ROLES,SCRIPT,sim
from .turn_replay import paired,STEP,score

ALL = (*ROLES,'original')


def audit_updates(r,model):
    bins = {}
    pending = {}
    prev = old = [x/STEP for x in r['prefix']['origin']]
    origin = prev.copy()
    changed = updates = count = 0
    for t in r['trace']:
        applied = [x/STEP for x in t['issued']]
        if t['effect']['n']>=2 and t['started'] and not t['stopped']:
            note = t['undo']
            count += 1
            for j in range(1,4):
                now = note['raw'][j-1]
                # Reconstruct both relative and absolute slew and travel limits.
                a = prev[j]
                read = t['readout']
                u = a+read['change'][j-1]/STEP if read else origin[j]+.75*(a-origin[j])
                goal = min(a+8,34,origin[j]+34,max(a-8,-34,origin[j]-34,math.floor(u+.5)))
                assert goal==now,(r['seed'],t['i'],j,goal,now)
                if j in pending:
                    k,b,c = pending.pop(j)
                    if r['role']=='online':
                        bins[k].append(source.fraction(b,c,now))
                        updates += 1
                key = source.feature(j,t,now-a,a-old[j])
                prior = source.forecast(model,key)
                samples = bins.setdefault(key,[prior,prior])
                weight = model['constant'] if r['role']=='constant' else sum(samples)/len(samples)
                assert key==note['keys'][j-1] and abs(weight-note['weights'][j-1])<1e-10
                if now!=a:
                    pending[j] = key,a,now
                assert applied[j]==now-math.copysign(math.floor(abs(now-a)*weight+.5),now-a)
                changed += int(applied[j]!=now)
        else:
            assert t['undo'] is None
        old,prev = prev,applied
    return dict(frames=count,changed=changed,updates=updates)


def compare_motion(a,b):
    x,y = paired.extract(a),paired.extract(b)
    assert bool(x)==bool(y)
    if not x:
        return None
    n = min(len(x),len(y))
    return {k:dict(matched=paired.measure(v[:n],'measured'),complete=paired.measure(v,'measured'),
                   issued=paired.measure(v[:n],'issued')) for k,v in [('learner',x),('base',y)]}


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(run.path(g)))
    refs = {r['seed']:r for r in sim.play.read(scene.path(g)) if r['role']=='combined'}
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    priors = json.loads(trial.prior.STATE.read_text())
    model = json.loads(MODEL.read_text())
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=run.policy),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (key,level,angle,j),place in scene.offers(g):
            ref = refs[key['seed']]
            batch = {k:next(rows) for k in ROLES}
            batch['original'] = ref
            with scene.view(g,*place):
                for k in ROLES:
                    r = batch[k]
                    first = score.audit.comparison.match(r,ref)
                    if first is not None:
                        assert next(t for t in r['trace'] if t['i']==first)['effect']['n']>=2
                    update = audit_updates(r,model)
                    case = key,level,angle,j,ref['estimate']
                    score.timing.timing(r,cost)
                    metric,hold = score.evaluate(r,case,k,engine,actuator,g)
                    metric.update(prediction=score.posterior(r,k,priors,True),first=first,undo=update)
                    if level is not None:
                        metric['comparisons'] = {u:compare_motion(r,batch[u]) for u in ALL if u!=k}
                    records.append((k,metric,hold))
    assert actuator.returncode==0 and next(rows,None) is None
    return records,process_time()-start


def comparison(groups,k,u):
    a,b = groups[k],groups[u]
    common = score.audit.full.strongest(a+b)
    diff = score.audit.full.compare(a,b,common)
    blocks = [r['comparisons'][u] for r in a if r['comparisons'][u]]
    movement = {m:{t:paired.totals([v[t][m] for v in blocks]) for t in ('learner','base')}
                for m in ('matched','complete','issued')}
    return dict(change=diff,motion=movement,n=len(blocks))


def grade(groups,waits,holds):
    def summary(level):
        return {k:score.audit.full.summary([r for r in v if level is None or r['level']==level])
                for k,v in groups.items()}
    scores,weak,strong = summary(None),summary(.74),summary(.83)
    changes = {k:{u:comparison(groups,k,u) for u in ALL if u!=k} for k in ROLES}
    motion = {k:score.audit.prior.audit.panel_score.summary([dict(r,**r['movement']) for r in v])
              for k,v in groups.items()}
    checks,credit = {},{}
    for k in ROLES:
        entry = changes[k]['original']
        diff = entry['change']
        m = entry['motion']
        a,b = m['matched']['learner'],m['matched']['base']
        checks[k] = dict(fast=a['fast']<=.9*b['fast'],turns=a['turns']<=b['turns'],jerk=a['jerk']<=b['jerk'],
                         full=m['complete']['learner']['fast']<=m['complete']['base']['fast'],
                         pairs=diff['pair']['net']>=0,fourth=diff['triple']['net']>=0,
                         active=diff['active']['drop_best']>=0,weak=weak[k]['pair']>=weak['original']['pair'],
                         release=not motion[k]['early'] and
                         all(r['gate']==s['gate'] for r,s in zip(groups[k],groups['original'],strict=True))
                         and not any(r['wrote'] or r['allowed'] for r in waits[k]))
        credit[k] = {u:v['change']['active']['drop_best']>0 and
                     v['motion']['matched']['learner']['fast']<v['motion']['matched']['base']['fast']
                     for u,v in changes[k].items() if u in ('constant','frozenUndo')}
    return dict(scores=scores,weak=weak,strong=strong,changes=changes,checks=checks,credit=credit,motion=motion,
                advance={k:all(v.values()) for k,v in checks.items()},settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    archive = scene.ROOT/'results.json'
    old = json.loads(archive.read_text())
    assert all(score.base.digest(k)==v for k,v in old['pins'].items())
    assert json.loads(MODEL.read_text())==source.train(json.loads((source.ROOT/'results.json').read_text())['training'])
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    groups['original'] = [dict(r,role='original') for r in old['groups']['combined']]
    waits['original'] = old['waits']['combined']
    holds.extend(dict(v,role='original') for v in old['holds'] if v['role']=='combined')
    assert all(len(v)==32 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    out = grade(groups,waits,holds)
    files = {Path(__file__),Path(run.__file__),Path(__file__).with_name(SCRIPT+'.cjs'),archive,MODEL,
             ROOT/'PROTOCOL.md',source.ROOT/'results.json',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (source,paired,scene,trial,score)],
             *[Path(__file__).with_name(k+'.cjs') for k in ('body_diversity','observed_pitch','joint_moments')]}
    out.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['checks'],out['credit'],out['cpu'])
    for k,v in out['scores'].items():
        print(k,v)


if __name__=='__main__':
    main()
