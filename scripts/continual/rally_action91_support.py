"""CL2091. Historical reissue after the practice support decision."""
import sys
from pathlib import Path
import numpy as np

from . import rally_action91_live as live, rally_action91_transfer as previous
from .rally_action91_transfer import first, ROOT, trial, review, history

LOCK = ROOT/'SUPPORT.md'
SOURCE = ROOT/'supported.json.gz'


def calibrate(files):
    _,eye,lag,(_,shift),limits=first.ingredients(files)
    with live.CALIBRATION.open('xb') as output:
        np.savez_compressed(output,w=eye.w,cov=eye.cov,observations=eye.n,gram=lag.gram,rhs=lag.rhs,
                            n=lag.n,shift=shift)
    return limits


def confirm(skill,limits,r):
    p = r['sample']['public']
    values = r['values']
    step,lo,hi = limits
    ref = np.array(p['ref'][0])
    actor = live.Wide(skill,limits,p['f'],p['prev'],p['last'])
    archive = values['archive']
    for k in range(46):
        src = values['frozen'] if actor.use else archive
        if k>=len(src['q']):
            break
        x = p['frames'][k] if k<=4 else None
        u = actor.step(x,src['q'][k],ref,archive['tape'][k])
        selected = values['frozen'] if actor.use else archive
        np.testing.assert_allclose(u,selected['tape'][k],rtol=0.,atol=1.e-8)
        ref = np.clip(ref+step*u,lo,hi)
    assert actor.use is not None
    return dict(use=actor.use,cost=actor.cost,front=actor.stroke.front,
                source='frozen' if actor.use else 'archive',writes=min(46,len(selected['q'])))


def run():
    from . import rival_symmetry_match as match,rival_floor_shadow as shadow
    files = first.train.FILES|{LOCK,Path(__file__),Path(first.__file__),Path(previous.__file__),
             previous.OUTPUT,ROOT/'summary.json',ROOT/'effects.json',ROOT/'reissue.json'}
    limits = calibrate(files)
    skill = live.load(files)
    print('fences',skill.limits,flush=True)
    rows = []
    with match.native(files) as court:
        np.testing.assert_array_equal(court.limits,limits)
        for panel in ('reuse','later'):
            for s,state,tape,q in previous.full_history(panel,files):
                if s['branch']!='wide':
                    continue
                p=s['public']
                motor = first.player.Stroke(skill.banks,skill.eye,skill.lag,skill.body,limits,
                                           p['f'],p['prev'],p['last'],late=True)
                values = court.run(state,dict(archive=match.env.fixed(tape), frozen=first.Issue(motor,p)))
                shadow.measure(court,state,values,46)
                base = values['archive']
                g = base['grades'][0]
                assert (g['hit'],g['win'])==(s['hit'],s['won'])
                n = min(len(q),len(base['q']))
                np.testing.assert_allclose(q[:n],base['q'][:n],rtol=0.,atol=1.e-7)
                np.testing.assert_array_equal(values['frozen']['tape'][:4],tape[:4])
                r = dict(sample=s,values=values)
                r['decision'] = confirm(skill,limits,r)
                rows.append(r)
            print(panel,len(rows),round(history.cpu(),2),flush=True)
        assert len(rows)==72 and court.checks==432
    decisions=[]
    for r in first.old.verify(previous.OUTPUT)['rows']:
        d = confirm(skill,limits,r)
        s = r['sample']
        decisions.append(dict(index=s['index'],panel=s['panel'],decision=d))
    assert len(decisions)==153
    trial.save(SOURCE,files,rows=rows,decisions=decisions,fences=skill.limits,checks=court.checks)


if __name__=='__main__':
    sys.setrecursionlimit(8500)
    run()
