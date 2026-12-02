"""Prospective legal-flight atlas beyond the fixed TT261 sector boxes."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read
from .tt29_partner_fast import FastPracticePartner, NetRescuePracticePartner
from .tt37_opponent import MAX_CONTROL_STEPS
from .tt253_native_bounce import bounce as native_bounce
from . import tt261_sector_opponent as stock, tt263_reactive_opponent as old

ROOT = Path('artifacts/tt273_cell_opponent')
PROFILE = 'tt273-stock-positive-cell-v1'
ATLAS, ROUTES = stock.INNER, stock.ROUTES
OFFER_SOURCES = (Path('artifacts/tt263_reactive_opponent/entry-native-audit.json.gz'),
                 Path('artifacts/tt264_reactive_games/carried-native.json.gz'))
DEPTH = (-1.85,-1.60,-1.40,-1.20,-1.,-.85)
STRATA = ('high_new','moderate_new','low_or_wide_new','new_depth')
SIZE = 3


def cell(p):
    """TT272 standard grid with a separate depth shell."""
    return (int(np.floor(p[0]/.10)), int(np.floor(p[2]/.05)), int(np.searchsorted(DEPTH,p[1],side='right')-1))


def cell_bounds(k):
    ix,iz,dy = k
    return np.array([ix*.10,DEPTH[dy],iz*.05]), np.array([(ix+1)*.10,DEPTH[dy+1],(iz+1)*.05])


def observed_cells():
    result = set()
    for p in OFFER_SOURCES:
        for r in _read(p)['rows']:
            received = {o['leg']:o for o in r['placements']['delivered']}
            for q in r['replies']:
                if not q['legal_delivery']:
                    continue
                t = received[q['leg']]['near_contact']
                xyz = q['actual_physical_support']['state'][1:4] if q['actual_physical_support'] else t['ball'] if t else None
                if xyz is not None:
                    result.add(cell(xyz))
    return result


class Patches:
    def __init__(self):
        receipt = _read(stock.ROUTE_INDEX)
        if receipt['program_paths_sha256'] != _hash(ROUTES):
            raise ValueError('Changed independent motion source')
        records = defaultdict(list)
        for route in _read(ROUTES)['rows']:
            for r in route['attained']:
                k = cell(r['ball_center'])
                if (0<=k[2]<len(DEPTH)-1 and r['normal'][1]>=stock.WITNESS_NORMAL_Y
                    and r['clearance_lower_bound_m']>=.008 and r['ingress_vectors']):
                    records[k].append(dict(r, program=route['program']['id']))
        self.seen = observed_cells()
        self.seen_xz = {k[:2] for k in self.seen}
        self.programs = {k:len({r['program'] for r in rs}) for k,rs in records.items()}
        self.records = {k:rs for k,rs in records.items() if self.programs[k]>=2}
        self.known_library_size = len(self.records)
        self.strata = defaultdict(list)
        for (x,z,y) in sorted(self.records):
            k=(x,z,y); low,hi=cell_bounds(k); cx,cy,cz=(low+hi)/2
            if k in self.seen or not (.875<cz<1.351 and abs(cx)<.46):
                continue
            if k[:2] in self.seen_xz:
                self.strata['new_depth'].append(k)
            elif cz>=1.25:
                self.strata['high_new'].append(k)
            elif abs(cx)>=.245 or cz<1.00:
                self.strata['low_or_wide_new'].append(k)
            else:
                self.strata['moderate_new'].append(k)
        self.ingress = np.asarray(receipt['eligibility']['ingress_velocities_mps'])
        self.ingress /= np.linalg.norm(self.ingress,axis=1,keepdims=True)
        self.all = {k:self.build(rs) for k,rs in self.records.items()}

    def build(self, rs):
        return (rs,np.asarray([r['ball_center'] for r in rs]), np.asarray([r['normal'] for r in rs]),
                np.asarray([r['lead_s'] for r in rs]),
                np.asarray([[j in r['ingress_vectors'] for j in range(len(self.ingress))] for r in rs]))

    def screen(self, path, k, target=None, *, only=None):
        p = np.asarray(path)
        if p.ndim!=2 or p.shape[1]<7 or len(p)<2:
            return None
        k=tuple(k); rs,c,n,phase,rays=self.all[k]
        lo,hi=cell_bounds(k)
        clip=(p[:,1:4]>=lo-.023)&(p[:,1:4]<=hi+.023)
        if not np.any(np.all(clip,axis=1)):
            return None
        s=p[:,1:4]@n.T-np.einsum('ij,ij->i',c,n)
        j,i=np.nonzero((s[:-1]>=0.)&(s[1:]<0.)&(np.diff(p[:,0])[:,None]<=.008))
        if not len(j):
            return None
        alpha=s[j,i]/(s[j,i]-s[j+1,i]); q=p[j,:7]+alpha[:,None]*(p[j+1,:7]-p[j,:7]); xyz=q[:,1:4]; v=q[:,4:7]
        normal_speed=-np.einsum('ij,ij->i',v,n[i]); radial=np.linalg.norm(xyz-c[i],axis=1); delay=abs(q[:,0]-phase[i])
        direction=v/np.maximum(1e-10,np.linalg.norm(v,axis=1,keepdims=True)); ray=(direction@self.ingress.T>=stock.DIRECTION_MATCH)&rays[i]
        good=((radial<=stock.PATCH_RADIUS)&(normal_speed>=.55)&np.any(ray,axis=1)
            &np.all((xyz>=lo)&(xyz<hi),axis=1)&(q[:,0]>=stock.PHASE_DURATION[0])&(q[:,0]<=stock.PHASE_DURATION[1])
            &(delay<=stock.WITNESS_SLACK)&(-v[:,1]>=stock.Y_SPEED[0])&(-v[:,1]<=stock.Y_SPEED[1])
            &(abs(v[:,0])<=1.55)&(v[:,2]>=stock.VERTICAL_SPEED[0])&(v[:,2]<=stock.VERTICAL_SPEED[1]))
        if only is not None:
            good &= i==only
        distance=np.zeros(len(j))
        if target is not None:
            d=abs(xyz-np.asarray(target)[:3]); good &= np.all(d<=stock.TARGET_MARGIN,axis=1)
            distance=np.linalg.norm(d,axis=1)
        valid=np.flatnonzero(good)
        if not len(valid):
            return None
        ix=valid[np.argmin(radial[valid]+.025*delay[valid]+.35*distance[valid])]
        return dict(cell=list(k),state=q[ix].tolist(),witness_index=int(i[ix]),program=rs[i[ix]]['program'],
                    radius_m=float(radial[ix]),inward_mps=float(normal_speed[ix]),
                    phase_difference_s=float(delay[ix]),target_error_m=float(distance[ix]),
                    direction_matches=np.flatnonzero(ray[ix]).tolist(),evidence='independent_ingress_route')

    def route_goals(self,c,k_random):
        choices=self.strata[c]
        p=np.sqrt([self.programs[k] for k in choices]); p=p/p.sum()
        order=k_random.choice(len(choices),size=min(SIZE,len(choices)),replace=False,p=p)
        for idx in order:
            k=choices[idx]; rows=self.records[k]; progs=sorted(set(r['program'] for r in rows))
            key=progs[int(k_random.integers(len(progs)))]; eligible=[r for r in rows if r['program']==key]
            witness=eligible[int(k_random.integers(len(eligible)))]; center=np.array(witness['ball_center'])
            lo,hi=cell_bounds(k); jitter=np.asarray([.018,.023,.013])
            desired=k_random.uniform(np.maximum(lo,center-jitter),np.minimum(hi,center+jitter))
            speeds = (2.78,3.57) if desired[2]<1.05 else (3.06,3.93)
            yield dict(sector='cell:'+','.join(map(str,k)),cell=list(k),stratum=c,
                       target=[*desired.tolist(),float(k_random.uniform(*speeds))])

    def scan(self,path):
        return [proof for k in self.all if (proof:=self.screen(path,k)) is not None]


@lru_cache(maxsize=1)
def atlas():
    return Patches()


def portfolio(c,leg, fallback=True):
    seed=[c['seed'],273179] if not leg else [c['reply_seed'],leg,273193]
    random=np.random.default_rng(seed)
    kind=c.get('atlas_stratum') if leg==0 else None
    if kind is None:
        kind=STRATA[int(random.integers(len(STRATA)))]
    rows=list(atlas().route_goals(kind,random))
    if fallback:
        rows.extend(old.portfolio(c,leg))
    return [dict(r,rank=i) for i,r in enumerate(rows)]


def draw(c,leg):
    return portfolio(c,leg)[0]['target']


class CellPartner(old.ReactivePartner):
    def __init__(self,a,*, fallback):
        self.fallback=fallback
        super().__init__(a,support=stock.atlas())

    def _outgoing(self, position, velocity, spin, min_y):
        req=self.requests[-1]
        if not req['sector'].startswith('cell:'):
            return super()._outgoing(position,velocity,spin,min_y)
        option=next(c for c in req['portfolio'] if c['sector']==req['sector'] and c['target']==req['target'])
        a=self.arena; depart=position,velocity,spin
        b=native_bounce(self.flight,depart,half_width=a.table_half_width,half_length=a.table_half_length)
        if b is None:
            return np.empty((0,7))
        self.leg_native_bounces += 1
        path=FastPracticePartner._outgoing(self,*depart,min(min_y,-1.85))
        proof=atlas().screen(path,option['cell'],option['target'])
        if proof is None:
            return np.empty((0,7))
        self.leg_geometry += 1
        self.qualified.append((velocity.tolist(),spin.tolist(),dict(proof,predicted_bounce=b.tolist())))
        return path

    def advance(self):
        a=self.arena
        if a.card is not None and a._last_hitter==1 and a.velocity[1]>.32 and self.reception!=a.contacts:
            leg=len(self.requests); choices=portfolio(a.card,leg,self.fallback); first=choices[0]
            self.targets=np.array([first['target']])
            self.requests.append(dict(leg=leg,target=first['target'],sector=first['sector'],draw=PROFILE,
                portfolio=choices,selected_index=None,selected_sector=None,selected_target=None,
                commit_time_s=None,time_s=float(a.data.time),reception=int(a.contacts),
                observed_ball=a.ball.tolist(),observed_incoming=a.velocity.tolist(),observed_spin=a.spin.tolist(),
                carriage=a.data.qpos[self.qpos:self.qpos+7].tolist()))
        self._refresh_bounce()
        NetRescuePracticePartner.advance(self)


def arena(cards=(), *, protocol='random', fallback=True, **settings):
    if protocol not in ('random',PROFILE):
        raise ValueError('Expected independent stock-cell launch law')
    defaults = dict(strike_ready='lateral', width=384, height=288, clearance_guard=True, fast_search=True,
                    max_steps=MAX_CONTROL_STEPS, rate_scale=.8, velocity_guard=True, motor_envelope=True,
                    guard_table=True, net_rescue=True)
    a=old.ReactiveArena(cards=cards,**(defaults|settings))
    a.partner=CellPartner(a,fallback=fallback)
    return a
