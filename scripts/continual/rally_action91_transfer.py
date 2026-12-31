"""CL2091. Carry the +4 direct readout to all archived CL2077 wide attempts."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np

from . import rally_action91_trial as first
from .rally_action91_trial import ROOT, trial, player, history, review

LOCK = ROOT/'TRANSFER.md'
OUTPUT = ROOT/'transfer.json.gz'
ACTORS = ('carry','frozen','reset')


class Reader(first.Reader):
    def reset(self):
        self.fresh = deepcopy(self.frozen)

    def stroke(self, public, role):
        eye,lag = {'carry':(self.eye,self.lag),'frozen':self.frozen,'reset':self.fresh}[role]
        return player.Stroke(self.bank,eye,lag,self.body,self.limits,public['f'],
                             public['prev'],public['last'],late=True)

    def learn(self, public):
        w = super().learn(public)
        eye,lag = self.eye,self.lag
        self.eye,self.lag = self.fresh
        try:
            assert w == super().learn(public)
        finally:
            self.eye,self.lag = eye,lag
        return w


def play(court,reader,s,state,tape):
    from . import rival_floor_shadow as shadow, rival_symmetry_match as match
    p = s['public']
    actors = {role:first.Issue(reader.stroke(p,role),p) for role in ACTORS}
    values = court.run(state,dict(archive=match.env.fixed(tape), **actors))
    base = values['archive']
    g = base['grades'][0]
    assert (g['hit'],g['win'])==(s['hit'],s['won'])
    n = min(s['n'],len(base['q']))
    np.testing.assert_allclose(base['q'][:n],p['q'][:n],rtol=0.,atol=1.e-7)
    for name,actor in actors.items():
        w = values[name]
        w.update(reads=actor.actor.reads,ref=actor.refs)
        np.testing.assert_array_equal(w['tape'][:4],tape[:4])
        np.testing.assert_allclose(w['q'][:5],p['q'][:5],rtol=0.,atol=1.e-7)
        assert len(w['reads'])==1
    shadow.measure(court,state,values,46)
    return values


def full_history(panel,files):
    """Preserve active motion through separation even on substep eight."""
    stream = first.attempts(panel,files,("wide","rejoin"))
    for _,p,t,m,_ in first.records(panel,files):
        if not m["j"] or m["trial"].get("branch") not in ("wide","rejoin"):
            continue
        s,state,_ = next(stream)
        assert s["index"] == [m["i"],m["p"],m["j"]]
        tape = np.zeros((46,5))
        u = np.asarray(p["actions"][t:t+46])[:,:5]
        tape[:len(u)] = u
        q,_ = trial.measured(p,t,len(u))
        yield s,state,tape,q
    assert next(stream,None) is None


def main():
    from . import rival_symmetry_match as match
    files = first.train.FILES|{Path(__file__),Path(first.__file__),first.DEVELOP,ROOT/'scores.json',LOCK,ROOT/'REISSUE.md',ROOT/'witness.json'}
    setup = first.ingredients(files)
    rows,lessons = [],[]
    with match.native(files) as court:
        np.testing.assert_array_equal(court.limits,setup[-1])
        for panel in review.ROLES:
            reader = Reader(*setup)
            current = None
            group = []
            for s,state,tape,q in full_history(panel,files):
                if current!=s['index'][0]:
                    current = s['index'][0]
                    reader.reset()
                before = [reader.eye.n,reader.lag.n,*[m.n for m in reader.fresh]]
                if s['branch']=='wide':
                    values = play(court,reader,s,state,tape)
                    actual = values['archive']['q']
                    n = min(len(q),len(actual))
                    np.testing.assert_allclose(q[:n],actual[:n],rtol=0.,atol=1.e-7)
                    group.append(dict(sample=s,before=before,values=values))
                writes = reader.learn(s['public'])
                lessons.append(dict(key=[panel,*s['index']],before=before,writes=writes,branch=s['branch']))
            print(panel,len(group),{k:(
                sum(r['values'][k]['grades'][0]['win'] for r in group),
                sum(r['values'][k]['grades'][0]['win'] and not r['sample']['won'] for r in group),
                sum(all(g['win'] for g in r['values'][k]['grades']) for r in group),
                sum(r['values'][k]['clearance']['negative'] for r in group))
                for k in group[0]['values']},round(history.cpu(),2),flush=True)
            rows.extend(group)
        assert len(rows)==153 and len(lessons)==261
        trial.save(OUTPUT,files,rows=rows,lessons=lessons,checks=court.checks)


if __name__=='__main__':
    sys.setrecursionlimit(8500)
    main()
