"""Teach a direct decision list between games using signed differences in rehearsal."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt772_competing_risk as B
from .tt4_transfer_trial import _read,_write,_hash

C = B.C
ROOT = Path('artifacts/tt773_paired_regret')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','locked','reset','no_guard','wins','faults','shuffled')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    C.check()
    files = [Path(__file__),C.PLAN,C.ROOT/'summary.json',B.PLAN,B.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='The TT772 learner mistook failures of its corrections for evidence that '
        'more corrections were needed. Practice after each complete parent game, comparing '
        'only signed reward changes relative to original on TT771 active grades. For each '
        'of four reflexes order previously observed cases by its physical risk feature. '
        'Choose one tail interval maximizing gains minus two per lost original success. '
        'At least two gains required, strictest tie. Priority center then brake then '
        'boost then raise, remove covered cases before fitting next. Never grade alternatives '
        'during movement. Compare carried and locked with reset, equal loss cost, only '
        'original wins, only original faults and shuffled paired evidence. Both historical '
        'sets and several prior policies observed earlier. Model training and test only.',
        gate='On later panel require carry >=5 net gains, <=2 losses, no net opening loss, '
        'more wins than reset, TT758 and shuffled. Require no more than two fewer retained '
        'earlier wins than before transfer. Report advantage vs simple hand rule and locked.'))


def risks(k):
    return [k['r'],-999. if k['depth']<=0. else k['depth'],-k['depth'],-k['off'][2]]


def learn(memory,role):
    if not memory:
        return [999.]*4
    x = np.array([risks(r['k']) for r in memory])
    y = np.array([r['grades'] for r in memory])[:,:,1].astype(int)
    if role=='shuffled':
        y = y[np.random.default_rng(773).permutation(len(y))]
    use = np.ones(len(y),bool)
    rules = []
    for j,s in enumerate(x.T,1):
        ix = np.argsort(-s,kind='stable')
        diff = y[:,j]-y[:,0]
        value = np.where(diff<0,diff*(1 if role=='no_guard' else 2),diff)
        if role=='wins':
            value[y[:,0]==0] = 0
        if role=='faults':
            value[y[:,0]==1] = 0
        score = (value*use)[ix].cumsum()
        best = int(np.argmax(score))
        cut = float(s[ix[best]]) if score[best]>=2 else 999.
        rules.append(cut)
        use &= s<cut
    return rules


def action(k,rules):
    if C.active(k):
        for j,(x,b) in enumerate(zip(risks(k),rules),1):
            if x>=b:
                return j
    return 0


def play(rows,role,mem,update):
    trace,changes = [],[]
    for i in range(24):
        sub = [r for r in rows if r['key'][0]==i and 'grades' in r]
        rules = learn(mem,role) if role!='reset' else [999.]*4
        changes.append(rules)
        for r in sub:
            j = action(r['k'],rules)
            trace.append([r['key'],j,bool(r['grades'][j][1]),bool(r['grades'][0][1]),r['first']])
        if update:
            mem.extend(sub)
    _,a,w,b,f = zip(*trace)
    w,b,f = np.array(w),np.array(b),np.array(f)
    return dict(wins=int(w.sum()),gain=int(sum(w&~b)),loss=int(sum(b&~w)),opening=int(w[f].sum()),
        base=int(sum(b)),actions=np.bincount(a,minlength=5).tolist(),rules=changes,trace=trace)


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    old = _read(C.ROOT/'summary.json')['rows']
    a,b = [[v for v in old if v['panel']==k] for k in C.PANELS]
    out = {}
    for role in ROLES:
        mem = []
        first = play(a,role,mem,True)
        before = play(a,role,mem,False)
        later = play(b,role,mem,role!='locked')
        after = play(a,role,mem,False)
        out[role] = dict(first=first,before=before,later=later,after=after)
        print(role,*[(v['wins'],v['gain'],v['loss']) for v in [first,before,later,after]],later['actions'])
    v = out['carry']
    controls = _read(B.ROOT/'summary.json')['out']
    z = v['later']
    ok = (z['wins']>=z['base']+5 and z['loss']<=2 and z['opening']>=controls['hold']['later']['opening']
          and z['wins']>max(controls['wide']['later']['wins'],out['reset']['later']['wins'],
                            out['shuffled']['later']['wins']) and v['after']['wins']>=v['before']['wins']-2)
    print(ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),out=out,advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
