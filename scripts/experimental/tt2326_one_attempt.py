"""Test whether graded feedback changes the next single attempt usefully."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2325_recorded_body as V, tt1951_supported_credit as K
from .tt4_transfer_trial import _read,_write,_hash

A,H,S,G,B = V.A,V.H,V.S,V.G,V.B
ROOT = Path('artifacts/tt2326_one_attempt')
PLAN = ROOT/'protocol.json'
SEED = 23261213
MODES = ('body','binary','wins','frozen','cold','neutral','prior')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(K.__file__),V.PLAN,V.ROOT/'summary.json',G.DATA,
             H.Q.ROOT/'summary.json',B.V.DATA]
    _write(PLAN,dict(pins={**_read(V.PLAN)['pins'],**S.W.T.G.B.A.pins(files)},modes=MODES,seed=SEED,
        method='The successful actions on both panels have been inspected. Test '
        'the fixed six TT2312 initial movements on these same inputs. One action '
        'per approach, carry memory from 20 rapid to 43 drill without reading '
        'unchosen outcomes. Use TT1951 kernel on onset and aligned body, 14 '
        'paired TT2260 rows and margin .05 vs TT2051. On public failure target '
        'half TT2322 observed motion score, on award one. Compare failure zero, '
        'skip failures, frozen, cold without paired selector rows, constant .25 '
        'on failure and always TT2051. All retain movements and the grader. '
        'Repeat in 32 permutations of launches within each panel. Cases and '
        'orders are dependent, no fresh scores or live continuity credit.',
        gate='Three extra awards vs TT2051 and more than all controls without '
        'either panel falling below prior. Also require wins over binary and '
        'constant on 24 of 32 orders for specific grade credit.'))


def inputs():
    y,_,order = H.Q.load()
    paired = y[:14,order['coverage']]
    train = H.Q.J.check('carry')['keys'][:14]
    ref = B.load()
    index = ref['k']>=14
    y = ref['paid'][index].reshape(63,24)[:,:6]
    with np.load(G.DATA) as f:
        body = f['scores'][0].reshape(63,24)[:,:6]
    mapped = [r for r in B.V.records()][14:]
    x = np.array([S.W.key([w['ticks'][0]],None,0) for _,_,_,_,w in mapped])
    partitions = []
    for start,end in [(0,20),(20,63)]:
        groups = {}
        for i in range(start,end):
            k = mapped[i][2]['launch']
            groups.setdefault(k,[]).append(i)
        partitions.append(list(groups.values()))
    assert {v[2]['launch'] for v in mapped[:20]}.isdisjoint(v[2]['launch'] for v in mapped[20:])
    rng = np.random.default_rng(SEED)
    orders = [np.arange(63)]
    for _ in range(32):
        orders.append(np.array([u for p in partitions for j in rng.permutation(len(p)) for u in p[j]]))
    return train,paired,x,y,body,orders


def play(role,data,order):
    train,paired,x,y,body,_ = data
    selector = K.Credit(train,paired,'cold' if role=='cold' else 'all')
    choices,won = [],[]
    for i in order:
        value = selector.predict(x[i])
        j = int(np.argmax(value))
        if role=='prior' or value[j]<=value[0]+.05:
            j = 0
        paid = bool(y[i,j])
        choices.append(j)
        won.append(paid)
        if role in ('frozen','prior') or (role=='wins' and not paid):
            continue
        reward = 1. if paid else (.5*body[i,j] if role in ('body','cold') else .25 if role=='neutral' else 0.)
        selector.feedback(x[i],j,reward)
    return choices,[sum(won[:20]),sum(won[20:])]


def report():
    d = inputs()
    assert all(np.array_equal(np.sort(o),np.arange(63)) for o in d[-1])
    out = {}
    for k in MODES:
        actions,panels = play(k,d,d[-1][0])
        shuffled = [sum(play(k,d,o)[1]) for o in d[-1][1:]]
        out[k] = dict(actions=actions,panels=panels,total=sum(panels),orders=shuffled)
    body = out['body']
    wins = {k:int(np.sum(np.array(body['orders'])>v['orders'])) for k,v in out.items()}
    passed = (body['total']>=out['prior']['total']+3 and all(body['total']>out[k]['total']
        for k in MODES[1:]) and all(a>=b for a,b in zip(body['panels'],out['prior']['panels'])))
    return dict(plan=_hash(PLAN),results=out,order_wins=wins,passed=passed,
                specific=all(wins[k]>=24 for k in ('binary','neutral')))


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    print({k:v['panels'] for k,v in s['results'].items()},s['order_wins'],s['passed'],s['specific'])
