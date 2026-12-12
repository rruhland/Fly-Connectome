"""Do earlier outcome labels still help after improving the foundation movement?"""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt827_lifetime_play as B, tt856_broad_transfer as V, tt850_mixed_consensus as X
from .tt4_transfer_trial import _read,_write,_hash

M,W,A = B.M,B.W,B.A
ROOT = Path('artifacts/tt859_renewed_competence')
PLAN = ROOT/'protocol.json'
ROLES = ('trio','carry','locked','cold')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = M.check()
    files = [Path(m.__file__) for m in (A,B,M,V,V.M,X)]+[Path(__file__),V.PLAN,V.ROOT/'summary.json',
        X.PLAN,X.ROOT/'summary.json',V.M.ROOT/'pilot.json',M.PLAN]
    lessons = []
    def train(f,role):
        files.append(f)
        z = _read(f)
        points = [z['point']] if role==0 else (z['live'] if role==1 else z)['points']
        for q in points:
            for w,c in zip(q['windows'],q['credit'],strict=True):
                x = w['ticks'][0]['x']
                if W.cue(x):
                    lessons.append([W.key(x).tolist(),0,int(c['legal'])])
        return z['end']
    counts = []
    for n in range(4):
        for i in V.M.indices(4):
            train(V.M.path(n,i,'trio'),1)
    counts.append(len(lessons))
    for n in range(2):
        for i in range(12):
            train(X.path(n,i,'trio'),2)
    counts.append(len(lessons))
    for i in range(12):
        state = train(V.ROOT/f'point-{i:02}.json.gz',0)
    counts.append(len(lessons))
    assert state['n']==[107,3138]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(start=state,lessons=lessons,counts=counts,roles=ROLES,
        design='Historical TT821 left practice with TT848 and TT856 final timing. '
        'Relearn TT823 movement reliability from TT848, TT850 and TT856 public '
        'outcomes on this motor in place of old motor results. No prior outcomes '
        'from TT821 or the earlier variants of that course. Nine TT820 teacher '
        'examples. All roles update timing. Trio disables the new movement, '
        'locked keeps the initial routing data, carry also adds actual experience, '
        'cold learns the routing rule with no prior outcomes. All 18 live points. '
        'No evaluation claim. Record total and left awards, median, first nine, '
        'paired first change, opponent and CPU.',
        gate='Carry more total and left paid than trio with no opening losses '
        'and at least .98 replies. To pursue transfer require also more than '
        'cold in first nine and more than locked overall. Stop if no movement '
        'changes. No tuning the selector on the results.')
    _write(PLAN,p)
    print(counts,flush=True)


class Memory(M.Memory):
    def choose(self,key):
        r = super().choose(key)
        if self.role=='trio':
            r['use'] = False
        return r


def report():
    p = M.check()
    m = V.M.Motor()
    m.wing = W.Wing(m)
    with M.context():
        data = {k:A.audit(k,p,m) for k in ROLES}
    s = {k:v[0] for k,v in data.items()}
    paired = {k:A.compare(data[k][1],data['trio'][1]) for k in ROLES[1:]}
    a,b = s['carry'],s['trio']
    skill = (a['total']>b['total'] and a['left_paid']>b['left_paid']
            and not paired['carry']['opening_loss'] and a['coverage']['reply_rate']>=.98)
    advance = skill and a['first']>s['cold']['first'] and a['total']>s['locked']['total']
    for k,r in s.items():
        print(k,r['total'],r['median'],r['first'],r['left_paid'],r['left'],r['wing'],r['coverage']['answered'])
    print(skill,advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,paired=paired,
                                   skill=skill,advance=advance))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,Memory=Memory),
              patch.object(M.J.D,'Motor',V.M.Motor)):
            report() if cmd=='report' else M.run(ROLES[int(cmd)])
