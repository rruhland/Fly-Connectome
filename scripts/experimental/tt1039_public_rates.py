"""Direct rate-limited control from one public movement forecast, two controls earlier."""
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.optimize import lsq_linear

from . import tt1021_unusual_referee as R, tt1036_bounded_teacher as A
from .tt4_transfer_trial import _hash, _read, _write

G, H = R.G, R.H
B, K = G.E.B, G.E.B.K
ROOT = Path('artifacts/tt1039_public_rates')
PLAN = ROOT/'protocol.json'
LABELS = ['prior','TT1001','early_unmodified','early_rates']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(R.__file__),Path(G.__file__),Path(A.__file__),
             Path(G.E.__file__),Path(B.__file__),Path(K.__file__),K.S.MODEL,K.O.MAP,
             B.V.P.RESPONSE,G.E.MODEL,R.PLAN,R.PUBLIC,R.FIXTURE,R.SUMMARY,G.PLAN]
    pins = R._plan()['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    train = {pt['card']['id'] for f in _read(B.PLAN)['games'] for pt in _read(Path(f))['points']}
    held = {_read(Path(b['f']))['points'][b['j']]['card']['id'] for b in R._plan()['jobs']}
    assert not train&held
    _write(PLAN,dict(pins=pins,labels=LABELS,
        method='New +8 readout on all historical TT994 prior unfamiliar +6 histories. '
        'Use one ongoing public movement and the TT1001 learned contact calibration '
        'from TT957. Predict the arm and ball two controls forward. When TT1001 '
        'would request a change, commit the remaining twelve drives and redistribute '
        'the predicted landing correction in available signed rate increments. '
        'Compare to the same commitment without any change, the +10 TT1001 '
        'correction and original. No teacher outputs, solutions, or search in '
        'either readout. Prepare all drives before TT1021 scoring. Report only '
        'agreements of original with historical awards, list all discrepancies. '
        'The scored tail uses zero drive with feedback after the twelve commands. '
        'Historical comparisons, no new game or qualification credit.',
        gate='Require at least four net saves over prior, more legal awards than '
        'both controls, no lost opening and no more than two lost historical wins.'))


def action(m,move,x,q,prev,ref,w):
    """The only public intervention at +8. Return the unedited and edited new commitments."""
    if x is None or x[4]>=-.85 or move.slow or (move.choice or {}).get('early'):
        return
    d = move.block if move.route and move.route['use'] else move.d[8:]
    if d.shape!=(12,5):
        return
    stride,lo,hi = m.limits[:,:5]
    state = A.Body.body(q,prev,ref)[None]
    path = [state[0,:5]]
    rates = []
    for u in d:
        r = state[:,:5]+state[:,10:]
        dr = np.clip(r+stride*np.clip(u-state@m.actor.gain.T,-.8,.8),lo,hi)-r
        rates.append(dr[0]/stride)
        state = K.H.step(state,dr,m.motor)
        path.append(state[0,:5])
    rates = np.array(rates)
    x1 = np.array(x)
    x1[:3] += x1[3:]/30.-[0.,0.,4.905/900.]
    x1[5] -= 9.81/30.
    path = np.array(path)
    z = K.strike(x1[None],m.mapper.predict(path[2:])[None])[0]
    gap,n = z[1:4],z[5:8]
    rel = gap-n*(gap@n)
    packet = dict(x=x1,z=z,rel=rel,effect=np.eye(5))
    features,y,_,pos = G.E.anticipate(packet)
    y += features@m.models[0]
    pos += [0.,.03,.015]
    radius = np.linalg.norm(y[:2])
    landing,slope = A.landing(pos,y[2:])
    if radius<=.068 and abs(landing[0])<=.45 and .32<=landing[1]<=1.12:
        return
    tick = z[0]*60.+2.
    j = int(np.clip(np.ceil(tick),3,12))
    f = tick-j+1
    query = path[j-1]*(1-f)+path[j]*f
    e = np.eye(5)*.001
    p = m.mapper.predict(np.vstack((query+e,query-e)))
    jac = (p[:5]-p[5:]).T/.002
    jac[3:] *= np.sign(p[0,4])
    op,Q = A.operators(j,m.actor.gain,stride,w)
    response,delay,dn = A.contact(z,jac,op,f)
    radial = y[:2]@response[[0,2]]/max(.002,radius)
    flight = slope@response[3:]
    scale = np.array([.30,.27])
    fit = np.vstack([radial/.016,flight/scale[:,None],response[3:]/1.2,
                     delay/.020,dn/.2,.24*Q,.12*np.eye(j*5)])
    goal = np.r_[min(0.,.047-radius)/.016,
                 (np.clip(landing,[-.25,.64],[.25,.85])-landing)/scale,np.zeros(7+j*10)]
    base = rates[:j].ravel()
    change = lsq_linear(fit,goal,bounds=(-.8-base,.8-base),method='bvls',tol=1e-8).x
    edit = (Q@change).reshape(j,5)
    result = d.copy()
    result[:j] += edit/max(1.,abs(edit).max()/.64)
    return d,result


def prepare():
    with np.load(B.V.P.RESPONSE) as f:
        w = f['w']
    m = G.motor('prior')
    cases,offers = [],[]
    for b in R._plan()['jobs']:
        game = _read(Path(b['f']))
        pt = game['points'][b['j']]
        mem = G.Memory('carry',game['start'])
        for p in game['points'][:b['j']]:
            for credit in p['credit']:
                mem.update(credit['eligibility'],credit['legal'])
        todo = {c['k']:c for c in b['cases']}
        for k,credit in enumerate(pt['credit']):
            if k in todo:
                c = todo[k]
                assert c['row']==len(cases)
                d,_ = H.original(m,pt,k)
                batch = np.stack([d]*4)
                window = pt['windows'][k]
                m.pre = window['pre']
                move = G.Select(m,mem)
                prev = np.array(m.pre[-1]['q'])
                for j,h in enumerate(window['ticks'][:11]):
                    x,q,ref = h['x'],np.array(h['q']),np.array(h['ref'])
                    u = move.step(j,x,q,prev,ref,m.limits)
                    assert u.tolist()==pt['actions'][window['t']+j]
                    if j==8:
                        blocks = action(m,move,x,q,prev,ref,w)
                        if blocks is not None:
                            batch[2:,2:] = 0.
                            batch[2:,2:14] = np.stack(blocks)
                    if j==10:
                        packet = B.gesture(m,move,x,q,prev,ref)
                        if packet is not None:
                            coef,_ = G.E.target(packet,m.models)
                            if np.any(coef):
                                batch[1,4:] = 0.
                                batch[1,4:14] = np.array(packet['drive'])+np.einsum('i,ijk->jk',coef,packet['basis'])
                    prev = q
                offers.append(batch)
                cases.append(dict(game=b['i'],point=b['j'],leg=k,launch=pt['card']['id'],
                                  paid=c['paid'],opening=pt['opening_count']+k==0))
            mem.update(credit['eligibility'],credit['legal'])
    return np.array(offers),cases


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    t = process_time()
    a = R.R._world(2)
    with G.course(a),H.S.C.NEAR.local.partner.enabled([]):
        drives,cases = prepare()
        cuts = R._load_cuts(R._plan())
        env = R.R._env(a)
        y = np.array([R.R._score(a,env,c,d)[0] for c,d in zip(cuts,drives,strict=True)])
    assert y[:,0].tolist()==_read(R.SUMMARY)['teacher_original']
    paid = np.array([r['paid'] for r in cases])
    valid = y[:,0]==paid
    opening = np.array([r['opening'] for r in cases])
    edits = np.any(drives!=drives[:,:1],axis=(2,3))
    gain = y[valid&~paid].sum(0)
    loss = (~y[valid&paid]).sum(0)
    first = (~y[valid&paid&opening]).sum(0)
    wins = y[valid].sum(0)
    advance = gain[3]-loss[3]>=4 and wins[3]>max(wins[:3]) and loss[3]<=2 and first[3]==0
    stats = dict(agreements=int(valid.sum()),edits=edits[valid].sum(0).tolist(),wins=wins.tolist(),
                 saved=gain.tolist(),lost=loss.tolist(),opening_lost=first.tolist(),advance=bool(advance))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),labels=LABELS,cases=cases,stats=stats,legal=y.tolist(),
        changed=edits.tolist(),differences=np.flatnonzero(~valid).tolist(),cpu=process_time()-t))
    print(stats,process_time()-t)


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()
