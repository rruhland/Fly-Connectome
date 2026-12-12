"""Share prediction errors across strokes with similar earlier outcomes."""
from pathlib import Path
import sys
import numpy as np
from . import tt1601_warning_practice as U
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1602_transfer_values')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','online','frozen','cold','independent','shuffled','greedy']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(U.__file__),U.PLAN,U.BANK,U.A.PLAN,U.C.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='Use the TT1546 public +6 feature. Predict legal outcomes for '
        'the ordinary finish and 60 direct joint gestures by kernel ridge from TT1601 '
        'practice. Share online errors between gestures with correlated training '
        'outcomes. Update only on the selected reward after choosing, never show '
        'other actions at test. Require predicted improvement >.1 and a prior '
        'failure estimate over half. Greedy omits both restrictions. Compare '
        'online vs frozen, no earlier examples, no sharing and shuffled practice '
        'contexts. Mixed launch-held practice first, then transfer mixed to TT1502, '
        'then mixed plus TT1502 to TT1543. Exclude same launch or release. '
        'No use of the known alerts or private teacher observations. Historical '
        'fixed incoming sequences. No simulated queries by the learner.',
        gate='Require >=3 net mixed and >=2 net on later panels combined with <=1 '
        'displaced transfer win, positive TT1543, no decline vs frozen, beat '
        'cold and shuffled on transfer. Report changes made by online feedback.'))


def kernel(x,y):
    return np.exp(-np.sum((x[:,None]-y[None])**2,axis=2)/32.)


class Values:
    def __init__(self,x,y,mode):
        self.mode = mode
        self.x = x
        if mode=='cold':
            self.x = x[:0]
            y = y[:0]
        if mode=='shuffled':
            y = np.random.default_rng(16021212).permutation(y)
        self.base = (y.sum(0)+.5)/(len(y)+1)
        self.base[0] = .5
        self.coef = np.linalg.solve(kernel(self.x,self.x)+.35*np.eye(len(y)),y-self.base)
        # Similarity comes from centered observed responses. Shrink toward
        # independent outcomes for rarely successful action types.
        centered = y-self.base
        similarity = centered.T@centered+np.eye(y.shape[1])*2
        scale = np.sqrt(np.diag(similarity))
        self.share = similarity/scale[:,None]/scale[None,:]
        if mode=='independent':
            self.share = np.eye(y.shape[1])
        self.memory = []

    def predict(self,q):
        value = self.base+(kernel(q[None],self.x)@self.coef)[0]
        if self.memory:
            previous,act,delta = map(np.array,zip(*self.memory))
            local = kernel(q[None],previous)[0]
            value += (local*delta)@self.share[act]
        return value

    def choose(self,q):
        if self.mode=='prior':
            return 0
        value = self.predict(q)
        k = int(value.argmax())
        if self.mode=='greedy' or (value[0]<.5 and value[k]>value[0]+.1):
            return k
        return 0

    def feedback(self,q,k,legal):
        if self.mode not in ('frozen','prior'):
            pred = self.predict(q)[k]
            self.memory.append((q,k,.35*(float(legal)-pred)))


def compare(earlier,test):
    ids = {r['launch'] for r in test}
    releases = {r['release'] for r in test}
    train = [r for r in earlier if r['launch'] not in ids and r['release'] not in releases]
    x = np.array([r['early'] for r in train])
    y = np.array([r['legal'] for r in train],float)
    models = [Values(x,y,name) for name in ROLES]
    out = []
    for r in test:
        q = np.array(r['early'])
        actions = [m.choose(q) for m in models]
        paid = [r['legal'][k] for k in actions]
        for m,k,b in zip(models,actions,paid,strict=True):
            m.feedback(q,k,b)
        out.append(dict(launch=r['launch'],prefix=r['prefix'],n=len(train),picks=actions,paid=paid))
    return out


def stats(rows):
    y = np.array([r['paid'] for r in rows])
    a = np.array([r['picks'] for r in rows])
    return dict(n=len(rows),legal=y.sum(0).tolist(),changed=(a!=0).sum(0).tolist(),
        saves=(~y[:,:1]&y).sum(0).tolist(),lost=(y[:,:1]&~y).sum(0).tolist(),
        revisions=int(sum(a[:,1]!=a[:,2])))


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    f = U.ROOT/'summary.json'
    s = _read(f)
    assert s['protocol']==_hash(U.PLAN)
    mixed,a,b = [[r for r in s['rows'] if r['panel']==name] for name in ('mixed','1502','1543')]
    rows = dict(mixed=[],early=compare(mixed,a),last=compare(mixed+a,b))
    for launch in dict.fromkeys(r['launch'] for r in mixed):
        rows['mixed'].extend(compare(mixed,[r for r in mixed if r['launch']==launch]))
    score = {k:stats(g) for k,g in rows.items()}
    score['transfer'] = stats(rows['early']+rows['last'])
    v,w,x = [score[k]['legal'] for k in ['mixed','transfer','last']]
    passed = (v[1]>=v[0]+3 and w[1]>=w[0]+2 and score['transfer']['lost'][1]<=1
          and x[1]>x[0] and w[1]>=w[2] and w[1]>max(w[3],w[5]))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),source=_hash(f),rows=rows,stats=score,passed=passed))
    print(ROLES,score,passed)


if __name__=='__main__':
    globals()[sys.argv[1]]()
