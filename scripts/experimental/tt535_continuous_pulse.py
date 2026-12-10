"""One physically rewarded antithetic update to a continuous TT529 coupled motor law."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt529_pulse_course as source, tt533_coupled_course as helpers
from . import tt521_live_reference as live
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = Path('artifacts/tt535_continuous_pulse')
PLAN = ROOT/'protocol.json'
SOURCES = ROOT/'sources.json.gz'
RESULT = ROOT/'results.json'
T, pulse = source.T, source.pulse
ORIGINAL = T.tilt.Player
SEED = 5351214
CAP = 270
LIMIT = .024
DIRECTIONS = np.array([[.80, -.60], [.80, .60]])
TRAIN_ROLES = ('zero', 'fixed', 'plus_0', 'minus_0', 'plus_1', 'minus_1')
PRESET = dict(zero=[0., 0.], fixed=[.024, 0.],
              **{f'{side}_{i}': (sign*LIMIT*d).tolist() for i,d in enumerate(DIRECTIONS)
                 for side,sign in [('plus',1.),('minus',-1.)]})


class Prefix(ORIGINAL):
    """Unchanged direct actor with one extra causal encoder sample."""
    def command(self, x, q, ref, stride, lo, hi):
        self.previous_q = np.asarray(q).copy()
        return super().command(x, q, ref, stride, lo, hi)


class Player(pulse.Player):
    """State-dependent signed TT529 pulse. Use the same command loop in play."""
    def __init__(self, theta=(0.,0.)):
        super().__init__()
        self.setup(theta)

    def setup(self, theta):
        self.theta = np.asarray(theta).copy()
        self.last_q = getattr(self, 'previous_q', None)
        self.armed = True
        self.starts = []
        self.completed_moves = []
        self.feature_by_tick = []
        self.nominal_reference = None
        self.pulse_phase = 0.

    def command(self, x, q, ref, stride, lo, hi):
        if x is not None and x[4] > .7 and x[1] > -.20:
            self.armed = True
        predicted = live.next_age(self.prior, x)
        active = self.enabled and not self.finished
        if self.armed and not active and predicted > 0 and T.C.admitted(x):
            self.completed_moves.extend(self.moves)
            self.configure('drive', 0.)
            self.armed = False
            self.starts.append(dict(t=self.calls, public_phase=predicted))
            active = True
        if active and x is not None and x[4] < -1.:
            feature = 0.
            if self.last_q is not None and self.theta[1] != 0.:
                mapper,_ = pulse.action.body.body()
                current, previous = mapper.predict([q, self.last_q])
                n = current[3:] * (1. if current[3:]@(-np.asarray(x[3:]))>=0. else -1.)
                closing = n @ ((current[:3]-previous[:3])*60.-np.asarray(x[3:]))
                feature = float(np.tanh((3.6-closing)/1.15))
            self.amount = float(np.clip(self.theta[0]+self.theta[1]*feature,-LIMIT,LIMIT))
            self.feature_by_tick.append([self.calls,feature,self.amount])
        out = super().command(x, q, ref, stride, lo, hi)
        if self.prior.age != predicted:
            raise ValueError('Installed public phase update was not causal-parity')
        self.last_q = np.asarray(q).copy()
        return out


def clone(player, theta):
    out = pulse.clone(player)
    out.__class__ = Player
    out.setup(theta)
    return out


def order(z):
    return digest_json([SEED,z['id'],z['leg'],z['key']])


def seal():
    if PLAN.exists():
        return check()
    ROOT.mkdir(parents=True,exist_ok=True)
    a,b = _read(source.PLAN),_read(helpers.PLAN)
    train = [dict(c) for c in a['cases']]
    for role in ('paid_control','wide_fault'):
        pool=sorted([c for c in b['cases'] if c['role']==role],key=order)
        train.extend(dict(c) for c in pool[:2])
    used={str(c['id']) for c in [*a['cases'],*b['cases']]}
    for c in train:
        c['role']='paid_control' if c['kind']=='legal' else 'fault'
    rows=[*_read(source.SOURCES)['rows'],*_read(helpers.SOURCES)['rows']]
    for w in _read(T.C.CORPUS)['rows']:
        if w['key'].startswith('stock/'):
            rows.append(dict(w,key='tt516/'+w['key']))
    W={w['key']:w for w in rows}
    available=[]
    for w in W.values():
        for r in w['receipt']:
            if r['cut'] is None or r['leg']>5 or str(w['id']) in used:
                continue
            leg=r['leg']
            later=leg+1<len(w['receipt']) and w['receipt'][leg+1]['paid']
            available.append(dict(key=w['key'],id=w['id'],leg=leg,scope=w['card']['exposure'],kind=r['kind'],
                                  role='paid_control' if r['kind']=='legal' else 'fault',stock_nextearned=later))
    held=[]
    def take(role, width, n):
        elig=[c for c in available if c['role']==role and c['scope']==width]
        for c in sorted(elig,key=lambda c:(not c['stock_nextearned'] if role=='paid_control' else False,order(c))):
            i=str(c['id'])
            if i in used:
                continue
            used.add(i)
            held.append(c);n-=1
            if n==0:
                return
        raise ValueError(f'Insufficient stock-only {role} {width}: need {n}')
    for role in ('fault','paid_control'):
        for width in ('compact','lateral'):
            take(role,width,3)
    for role, cases in [('train',train),('held',held)]:
        for j,c in enumerate(sorted(cases,key=order)):
            c.update(split=role,index=j)
    keys={c['key'] for c in [*train,*held]}
    _write(SOURCES,dict(rows=[W[k] for k in sorted(keys)]))
    files=[Path(__file__),Path(source.__file__),Path(pulse.__file__),Path(helpers.__file__),Path(live.__file__),
           Path(T.__file__),Path(T.tilt.__file__),source.PLAN,helpers.PLAN,source.SOURCES,helpers.SOURCES,T.C.CORPUS,
           SOURCES,T.tilt.stock.WEIGHTS]
    p=dict(schema='tt535_public_continuous_pulse_one_physical_update',seed=SEED,cases=[*train,*held],
           direction_basis=DIRECTIONS.tolist(),parameters=PRESET,limit_m=LIMIT,control_cap=CAP,
           features='bias and tanh((3.6-closing_speed_m_s)/1.15) from current/past RGB-calibrated '
                    'encoder pose and current inward stereo. Signed amplitude at each clock, clipped +/-.024 m. '
                    'TT529 smooth envelope; use actual causal camera feedback to rearm at each new receive.',
           scope='12 training parents from prior TT529 and TT533; plus 12 source-disjoint historical natural '
                 'held cuts withheld from fits and all both prior pulse assignments. No claim new release allocation. '
                 'No release, role, phase from native or score unavailable to public policy.',
           rewards='Two own receipts from each reached cut or natural ending. 1 for every legal return, '
                   'including an unanswered winner. Merit first + 2*second, additional -3 for losing the paired '
                   'stock first and -2 for losing its next legal. No bonus from optical or native geometry. '
                   'Unavailable second after natural ending is not a scored miss. Technical censor or unresolved target '
                   'blocks fitting. Through every probe keep same originally paid control and failed targets.',
           search='One signed matched stencil around stock, two linearly independent directions and identical '
                  'case batch; ARS-style normalized full two-direction mean update eta=.017. Residual stays bounded '
                  'by max-.024,+.024 at every clock. Same archive-cut zero control and fixed +.024 expose competence '
                  'and seed movement. No parameter sweep or repeat fit. Reissue learned on train and separately held.',
           gate='Report training and separately-held outcomes regardless of signs. A positive 2-return net and '
                'no lost held paid target needed even to ask for fresh whole games. No promotion from this screen.',
           pins={str(f):_hash(f) for f in files})
    _write(PLAN,p)
    return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:
            raise ValueError(f'Sealed TT535 path changed {f}')
    return p


def branch(w,c,s,theta):
    a,res=T.M.WORLD[0]
    cam,rig,stride,lo,hi=res
    s['plant'].restore(a)
    a.model.geom_rgba[:]=s['color']
    eye=deepcopy(s['eye'],{id(rig):rig})
    actor=clone(s['player'],theta)
    ref=s['ref'].copy()
    rows=[]
    done=capped=False
    j=c['leg']
    cpu,wall=process_time(),perf_counter()
    for t in range(s['t'],s['t']+CAP):
        first=t==s['t']
        q=s['q'].copy() if first else a.joints.copy()
        x=s['x'].copy() if first else T.MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        u=actor.command(x,q,ref,stride,lo,hi)
        rows.append(T.origin.packet(t,x,q,ref,u))
        _,_,done,capped,_=a.exchange(u,T.MP.FAR_COMMAND)
        ref=np.clip(ref+stride*u,lo,hi)
        obtained=rally_outcomes(a.events)
        if done or capped or (len(obtained)>j+1 and obtained[j+1]['reward'] is not None):
            break
    events=list(a.events)
    pl=a.point_placements()
    rr=rally_outcomes(events)
    target=rr[j] if len(rr)>j else None
    next_own=rr[j+1] if len(rr)>j+1 else None
    actual=pl['delivered'][j] if len(pl['delivered'])>j else None
    expected=w['placements']['delivered'][j]
    received=T.origin.arrival(events,actual) if actual and actual['near_bounce'] else None
    want=T.origin.arrival(w['events'],expected) if expected['near_bounce'] else None
    if received is None or received!=want:
        raise ValueError('The actual matched incoming bounced differently or was unavailable')
    if not np.any(theta):
        if [r['u'] for r in rows]!=w['actions'][s['t']:s['t']+len(rows)]:
            raise ValueError('Zero learned parameters did not reproduce stock controls')
        prefix=[e for e in w['events'] if e['time']<=float(a.data.time)+1.e-9]
        if digest_json(events)!=digest_json(prefix):
            raise ValueError('Zero learned parameters did not reproduce physical stock events')
    if not actor.starts or actor.starts[0]['t']!=s['t']:
        raise ValueError('Restored intervention did not start at the existing public trigger')
    return T.C.servo.util.normalize(dict(theta=theta,target=target,next_own=next_own,public=rows,
        events=events,placements=pl,incoming=received,expected=want,
        starts=actor.starts,feature=actor.feature_by_tick,moves=actor.completed_moves+actor.moves,
        natural_end=bool(done),censored=bool(capped or not(done or next_own and next_own['reward'] is not None)),
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


def payment(b,k):
    r=b[k]
    return int(bool(r and r['legal']))


def objective(zero, b):
    a,v=payment(b,'target'),payment(b,'next_own')
    x,y=payment(zero,'target'),payment(zero,'next_own')
    return a+2*v-3*max(x-a,0)-2*max(y-v,0)


def read_rows(p, split, stem):
    out=[]
    for c in sorted([c for c in p['cases'] if c['split']==split],key=lambda c:c['index']):
        path=ROOT/f"{stem}-{c['index']:02d}.json.gz"
        if path.exists():
            out.append(_read(path))
    return out


def fit(p):
    path=ROOT/'update.json'
    if path.exists():
        return _read(path)
    z=read_rows(p,'train','explore')
    if len(z)!=len([c for c in p['cases'] if c['split']=='train']):
        raise ValueError('Finish the matched training batch before fitting')
    scores={}
    for label in TRAIN_ROLES:
        scores[label]=[]
        for row in z:
            b=row['branches'][label]
            if b['censored'] or (b['target'] or {}).get('reward') is None:
                raise ValueError('Optimizer cannot fill absent outcome with a failure')
            scores[label].append(objective(row['branches']['zero'],b))
    observed=np.array([[np.mean(scores[f'{tag}_{i}']) for tag in ['plus','minus']]
                       for i in range(len(DIRECTIONS))])
    scale=max(.15,float(observed.std()))
    theta=np.clip(.017*((observed[:,0]-observed[:,1])@DIRECTIONS)/(len(DIRECTIONS)*scale),-LIMIT,LIMIT)
    r=dict(protocol_sha256=_hash(PLAN),theta=theta.tolist(),actual_merit_per_train_branch=scores,
           paired_mean_return_merits=observed.tolist(),scale=scale)
    _write(path,r)
    print('TT535 fitted theta',r,flush=True)
    return r


def course(core, stages):
    p=check()
    os.sched_setaffinity(0,{core})
    T.C.worker((core,))
    W={w['key']:w for w in _read(SOURCES)['rows']}
    starts=perf_counter()
    for stage in stages:
        if stage=='explore':
            roles=PRESET; split='train'
        elif stage=='train':
            roles={'learned':fit(p)['theta']}; split='train'
        else:
            roles={'zero':PRESET['zero'],'fixed':PRESET['fixed'],'learned':fit(p)['theta']}; split='held'
        for c in sorted([c for c in p['cases'] if c['split']==split],key=lambda c:c['index']):
            path=ROOT/f"{stage}-{c['index']:02d}.json.gz"
            if path.exists():
                continue
            w=W[c['key']]
            with patch.object(T.M.C.core,'draw',T.family_law(w)), T.C.NEAR.local.partner.enabled([]):
                with patch.object(T.tilt,'Player',Prefix):
                    s=T.prepare(w,c)
                checkpoint=helpers.freeze_helpers()
                copies={}
                for role in sorted(roles,key=lambda k:digest_json([SEED,c['index'],stage,k])):
                    helpers.restore_helpers(checkpoint)
                    copies[role]=branch(w,c,s,roles[role])
                _write(path,dict(case=c,prefix_cpu_s=s['prefix_cpu_s'],branches=copies))
                print('TT535',stage,c['index'],c['id'],c['leg'],c['scope'],c['role'],
                      [(k,payment(v,'target'),payment(v,'next_own'),v['censored']) for k,v in copies.items()],
                      flush=True)
        if stage=='explore':
            fit(p)
    print('TT535 elapsed',perf_counter()-starts,flush=True)
    report()


def report():
    p=check()
    out=dict(protocol_sha256=_hash(PLAN),update=_read(ROOT/'update.json') if (ROOT/'update.json').exists() else None)
    for stage,roles in [('train',('zero','fixed','learned')),('held',('zero','fixed','learned'))]:
        base=read_rows(p,'train','explore') if stage=='train' else []
        if base:
            base={z['case']['index']:z['branches'] for z in base}
        rows=read_rows(p,stage,stage)
        W=[]
        for row in rows:
            c=row['case']
            data=row['branches'] if stage=='held' else {**base[c['index']],**row['branches']}
            compare={}
            for r in roles:
                b=data[r];z=data['zero']
                a=payment(b,'target'); v=payment(b,'next_own')
                compare[r]=dict(first=a,second=v,paid_loss=payment(z,'target') and not a,
                    second_loss=payment(z,'next_own') and not v,repair=not payment(z,'target') and a,
                    new_second=not payment(z,'next_own') and v, next_delivered=b['next_own'] is not None,
                    first_power=bool(b['target'] and b['target']['powered']),
                    second_power=bool(b['next_own'] and b['next_own']['powered']),
                    legal_wins=sum(bool(b[k] and b[k]['won_on_return']) for k in ('target','next_own')),
                    merit=objective(z,b),censored=b['censored'],starts=len(b['starts']),
                    cpu_s=b['cpu_s'])
            W.append(dict(case=c,values=compare))
        agg={k:{f:sum(x['values'][k][f] for x in W) for f in
                ('first','second','paid_loss','second_loss','repair','new_second','next_delivered','first_power',
                 'second_power','legal_wins','merit','censored','cpu_s')} for k in roles}
        out[stage]=dict(n=len(W),rows=W,aggregate=agg)
    _write(RESULT,out)
    print({k:v['aggregate'] for k,v in out.items() if k in ('train','held')},flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('seal','course','explore','train','held','report'))
    ap.add_argument('--core',type=int,default=3)
    args=ap.parse_args()
    if args.stage=='seal':
        print([(c['split'],c['id'],c['leg'],c['role'],c['scope']) for c in seal()['cases']],flush=True)
    elif args.stage=='report':
        report()
    else:
        course(args.core,('explore','train','held') if args.stage=='course' else (args.stage,))
