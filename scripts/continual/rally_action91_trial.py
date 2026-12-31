"""CL2091. Native archival cut evaluator. All teaching windows are public, chronological."""
import sys
from pathlib import Path
from copy import deepcopy
import numpy as np

from . import rally_action91_fit as train
from .rally_action91_fit import ROOT, review, player, old, trial, history

DEVELOP = ROOT/'develop.json.gz'


def records(panel, files):
    if panel not in review.ROLES:
        yield from trial.streams(panel,files)
        return
    root = review.FIELD
    paths = [root/f'{panel}-{i}.json.gz' for i in range(24)]
    files.update(paths)
    yield from review.witness.examples(paths,root/f'{panel}.json',root/f'cuts-{panel}.npz',files)


def attempts(panel, files, branches):
    from . import rival_symmetry_match as match
    for (_, _, state),p,t,m,_ in records(panel, files):
        if not m['j']:
            continue
        b = m['trial'].get('branch','wait')
        if b not in branches:
            continue
        r = m['r']
        end = min(46,r.get('recovery',r['tick']+46)-r['tick'],len(p['obs'])-t)
        assert end > player.K
        obs = p['obs'][t:t+end]
        x = [v[1] for v in obs]
        q,ref = trial.measured(p,t,end)
        # The archive is truncated at the hit only in the diagnostic comparator.
        n = match.check_start(p,m,t)
        assert n > player.K
        grade = p['placements']['delivered'][m['j']]
        tape = np.zeros((46,5))
        tape[:n] = np.asarray(p['actions'][t:t+n])[:,:5]
        public = dict(f=r['choice']['f'],prev=p['obs'][t-1][2],last=p['actions'][t-1][:5],
                      frames=x,first=tape[:player.K],q=q,ref=ref)
        s = dict(panel=panel,index=[m['i'],m['p'],m['j']],branch=b,public=public,n=n,
                 pending=m['trial'].get('trigger'),hit=bool(grade['near_contact']),won=grade['near_landed'])
        yield s,state,tape


class Reader:
    def __init__(self, bank, prior, response, body, limits):
        self.bank,self.body,self.limits = bank,body,limits
        self.eye,self.lag = deepcopy(prior),deepcopy(response)
        self.frozen = prior,response

    def stroke(self, public, role):
        eye,lag = self.frozen if role=='frozen' else (self.eye,self.lag)
        return player.Stroke(self.bank,eye,lag,self.body,self.limits,public['f'],
                             public['prev'],public['last'],late=role=='late')

    def learn(self, public):
        observation = player.vision.Observation(public['f'])
        for x in public['frames']:
            observation.read(x)
        return [observation.teach(self.eye), self.lag.update(public['q'],public['ref'])]


class Issue:
    def __init__(self, actor, p):
        self.actor, self.frames, self.first = actor,p['frames'][:player.K+1],p['first']
        self.refs = []

    def __call__(self,k,q,ref):
        if k>=46:
            return np.zeros(5)
        assert k==len(self.refs)
        self.refs.append(np.array(ref[:5]))
        x = self.frames[k] if k<=player.K else None
        return self.actor.step(x,q,ref,self.first[k] if k<player.K else None)


def ingredients(files):
    from . import rival_floor_shadow as shadow
    old.verify(train.FIT)
    files.update([train.FIT, train.BANK, Path(train.__file__),Path(shadow.__file__),
                  Path(review.witness.__file__),Path(player.vision.transit.__file__),
                  Path(player.vision.transit.cam.__file__),Path(player.support.__file__),
                  Path(player.support.support.__file__),Path(player.support.support.stock.__file__),
                  Path(player.support.support.stock.first.__file__)])
    eye = trial.acquire(files)
    base = np.load(trial.PRACTICE)
    lag = player.response.Inverse(base['gram'],base['rhs'],int(base['n']))
    arm, shift, limits = trial.ingredients(files)
    with np.load(train.BANK) as fit:
        bank = [player.Map(*(fit[k+i] for k in 'kzc')) for i in ('0','1')]
    return bank,eye,lag,(arm,shift),limits


def evaluate(court,reader,s,state,tape,roles):
    from . import rival_floor_shadow as shadow, rival_symmetry_match as match
    p = s['public']
    actors = {role:Issue(reader.stroke(p,role),p) for role in roles}
    values = court.run(state,dict(archive=match.env.fixed(tape), **actors),heights=(0.,))
    base = values['archive']
    g = base['grades'][0]
    assert (g['hit'],g['win'])==(s['hit'],s['won']),s['index']
    n = min(s['n'],len(base['q']))
    np.testing.assert_allclose(base['q'][:n],p['q'][:n],rtol=0.,atol=1.e-7)
    for name,actor in actors.items():
        w = values[name]
        w.update(reads=actor.actor.reads,ref=actor.refs)
        if name=='late':
            np.testing.assert_array_equal(w['tape'][:4],tape[:4])
        np.testing.assert_allclose(w['q'][0],p['q'][0],rtol=0.,atol=1.e-7)
    shadow.measure(court,state,values,46)
    before = [reader.eye.n,reader.lag.n]
    added = reader.learn(p)
    return dict(sample=s,before=before,added=added,values=values)


def run(panels, branches, roles, dest, extra=()):
    from . import rival_symmetry_match as match
    files = train.FILES|{Path(__file__),*extra}
    setup = ingredients(files)
    rows = []
    with match.native(files) as court:
        np.testing.assert_array_equal(court.limits,setup[-1])
        for panel in panels:
            reader = Reader(*setup)
            group = []
            for s,state,tape in attempts(panel,files,branches):
                r = evaluate(court,reader,s,state,tape,roles)
                group.append(r)
                if len(group)%20==0:
                    print(panel,len(group),round(history.cpu(),2),flush=True)
            rows.extend(group)
            for b in branches:
                part = [r for r in group if r['sample']['branch']==b]
                print(panel,b,len(part),{k:(
                    sum(r['values'][k]['grades'][0]['win'] for r in part),
                    sum(r['values'][k]['grades'][0]['win'] and not r['sample']['won'] for r in part),
                    sum(r['values'][k]['clearance']['negative'] for r in part))
                    for k in group[0]['values']},round(history.cpu(),2),flush=True)
        trial.save(dest,files,rows=rows,checks=court.checks)


if __name__=='__main__':
    sys.setrecursionlimit(8500)
    run(('reuse','later'), ('wide','rejoin'), ('carry','frozen','late'), DEVELOP)
