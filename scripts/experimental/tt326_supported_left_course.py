"""Commission supported left replies on identical real later feeds; retain complete training points only if viable."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt324_mixed_later_course as old, tt326_far_audit as evidence, tt326_gate_projection as decomposition
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=evidence.ROOT
PLAN=ROOT/'protocol.json'
CAL=ROOT/'calibration.json.gz'
TEST=ROOT/'held-supply.json.gz'
NEW=ROOT/'commissioned-law.json'
GATE=ROOT/'course-boundary.json'
g=old.g
OP=old.OP
SEED=326021226
N=8
# Multiple distinct positive stock-native route cells; no new geometry or relaxed timing.
REGIONS={
 'outer_mid':((-4,20,2),(-4,21,2)),
 'forward':((-4,19,3),(-4,20,3),(-3,19,3),(-3,21,3)),
 'deep_inner':((-3,23,1),),
}
SPEEDS={'outer_mid':(2.55,3.28),'forward':(2.52,3.22),'deep_inner':(2.66,3.40)}
JITTER=np.array([.022,.029,.018])


def adapted_left(c,leg,fallback=True):
    normal=old.ORDINARY(c,leg,fallback); rg=np.random.default_rng([c['reply_seed'],leg,SEED,411]); wants=[]
    for j,i in enumerate(rg.permutation(len(REGIONS))):
        group=list(REGIONS)[i]; cells=REGIONS[group]; k=cells[int(rg.integers(len(cells)))]; a=OP.atlas()
        data=[r for r in a.records[k] if r['ball_center'][0]<=-.244]
        programs=sorted({q['program'] for q in data})
        used=programs[int(rg.integers(len(programs)))]; alts=[q for q in data if q['program']==used]
        row=alts[int(rg.integers(len(alts)))]; b=np.array(row['ball_center']);lo,hi=OP.cell_bounds(k);hi[0]=min(hi[0],-.240)
        dest=rg.uniform(np.maximum(lo,b-JITTER),np.minimum(hi,b+JITTER))
        wants.append(dict(rank=j,sector='cell:'+','.join(map(str,k)),cell=list(k),stratum=f'tt326-supported-left-{group}',
                          target=[*dest.tolist(),float(rg.uniform(*SPEEDS[group]))]))
    return wants+normal[3:]


def composite(c,leg,fallback=True):
    if leg and old.mode(c,leg)=='left':return adapted_left(c,leg,fallback)
    return old.menu(c,leg,fallback)


def composite_mixed_assess(c,leg,fallback=True):
    if not leg:return old.ORDINARY(c,leg,fallback)
    return composite(c,leg,fallback)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('TT326 source provenance changed')
    return p


def seal():
    if PLAN.exists():return checked()
    earlier=old.checked();_read(decomposition.OUT); a=OP.atlas()
    for k in (z for q in REGIONS.values() for z in q):
        if k not in a.records or len({r['program'] for r in a.records[k] if r['ball_center'][0]<=-.244})<1:
            raise ValueError('A selected positive cell lacks native stock-route support on the chosen actual side')
    base=old.FIRST.pool;raw=base.measured_launches(g.FEEDS); _,_,seeds,deny,bounds,_=base.reference.candidate_pool()
    for f in g.manifests(before=326):
        for y in g.fresh.records(_read(f)):
            i=y.get('id',y.get('release')); 
            if i in raw:deny.add(i)
            seeds.update(y[k] for k in ('seed','reply_seed') if isinstance(y.get(k),int))
    fill=[i for i in base.eligible(raw,deny,bounds) if i%16==8]
    rng=np.random.default_rng(SEED); ids=rng.choice(fill,N,replace=False)
    def seed():
        while (n:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(n);return n
    fresh=[dict(card(int(i),'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    pins=(old.PLAN,old.COMMISSION,evidence.OLD,decomposition.OUT,old.SOURCE,g.weights(old.SOURCE),old.FROZEN,old.BASE,
          Path(__file__),Path(OP.__file__),OP.ATLAS,OP.ROUTES,*OP.OFFER_SOURCES,old.left.ROOT/'left-ledger.json',g.FEEDS,
          Path(old.driver.__file__),Path(old.driver.__file__).with_name('tt316_exact_far_drive.cpp'))
    p=dict(schema='tt326-later-left-attained-cell-law-1',pins={str(f):_hash(f) for f in pins},ready=earlier['ready'],
           starting_bank=earlier['initial'],calibration_cases=earlier['commission_cases'],
           fresh=fresh,fresh_shots={str(i):base.rotate(raw[int(i)]) for i in ids},original_raw_residue=8,
           regions=REGIONS,requested_speed=SPEEDS,assessment=earlier['assessments'],
           practice=earlier['practice'],shots=earlier['shots'],cap=earlier['cap'],
           rationale='The existing low-left mirror hit a known stock route geometrically, generally too early. '
                     'These three physically supported family bands produce independently varied target height, lateral aim and depth '
                     'with a modest lower paced shot. Use the original independently attained phase/direction and legal bounce gates. '
                     'The three new slots do not change the number of alternatives or fallback suffix. Do not count requests as shots. '
                     'Measured low-touch point or true full-depth low still grades separately from a left exposure.',
           design='Commission on the same six actually scored later feeds. Then build genuinely new later feeds from eight sealed '
                  'distinct native original releases with unchanged stock learning frozen. The stock prefix stops after the first real paid '
                  'return or terminal and makes no training writes. Reissue those same commands with old/new opponent laws on the '
                  'immediate reply only. Keep no paid feed and failed far return separate. A moved arm can censor the depth range '
                  'without implying a missed left. Launch no live training unless both tests pass.',
           gate='Calibration and fresh each require >=3 actual independently verified later left exposures chosen from the new slots, '
                'spanning >=2 supported left bands and >=.12 m depth or >=.055 m lateral extent. Fresh required to improve independently '
                'verified selected left exposure by >=2 over original mirror, with >=5 genuine legal prior feeds. Do not reduce the gate '
                'if a cohort has too few eligible feeds. At most one family law on this allocation. Later right support remains TT324.',
           training='Only on commission release, 12 exact TT314 complete ordinary FIFO practice points, identical original low-right '
                    'openers. Later independent mixture .4 supported left, .4 old strict low-right, .2 stock. Every original credit '
                    'and subsequent reply retained. Evaluation opponents remain the archived independent physical laws.',
           stage='Do not use narrow true-low left label for realized broad/late arm exposure. Strict below-1 m outcomes still separate. '
                 'No claim of ordinary-law equivalence or learning from commission.')
    _write(PLAN,p);print('TT326 sealed paired fresh invitation',[c['id'] for c in fresh],flush=True)
    return p


def actual_left(rec):
    if not rec:return None
    ar=rec['tt324']; v=rec.get('exact_new_cell') or rec.get('physical_new_cell')
    x=v['state'][1:4] if v else ar['contact_center'] if rec.get('same_cell_touch') else ar['primary']
    if (x is None or not ar['actual_timed_or_contact'] or not -.46<=x[0]<=-.24 or not -1.61<=x[1]<=-1.00 or not x[2]<1.20):
        return None
    return x


def paid_prefix(r):
    offers=r['placements']['delivered']
    if not offers or not offers[0]['near_landed']:return None
    e=next(w for w in r['events'] if w['kind']=='legal_return' and w['side']==1 and w['time']>offers[0]['near_bounce']['time'])
    return e,int(np.ceil(e['time']/old.DT-1e-8)),arrival(r['events'],offers[0])


def reissue(p,r,c,role,start):
    event,limit,h=start; aim=adapted_left if role=='new' else lambda c,j,f=True:old.wing_menu(c,j,'left',f)
    def selected(c,j,fallback=True):
        if j==1:return aim(c,j,fallback)
        return ((old.FIRST.menu if r['tt324_first_law']=='low' else old.ORDINARY)(c,j,fallback))
    with patch.object(OP,'portfolio',selected),old.driver.enabled(),centered(p['ready']),closing(OP.arena()) as a:
        a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']); t=old.Trace(a); issued=[]; st=process_time()
        with patch.object(a,'_contacts',t.capture):
            for j in range(a.max_steps):
                u=r['actions'][j] if j<limit else np.zeros(a.action_size)
                _,_,done,trunc,_=a.exchange(u,np.zeros(5));issued.append(list(u))
                if done or trunc:break
        pos=a.point_placements(); events=a.events
        if not pos['delivered'] or arrival(events,pos['delivered'][0])!=h or digest_json(event) not in {digest_json(q) for q in events}:
            raise ValueError('Far trial did not preserve preceding actual scored physical feed')
        for req in pos['requested']:
            if req['portfolio']!=selected(c,req['leg']):raise ValueError('Unspecified far planning menu')
        later=next((v for v in t.result(pos,events) if v['leg']==1),None)
        req=pos['requested'][1] if len(pos['requested'])>=2 else None
        if later and not later['tt324']['actual_timed_or_contact']:raise ValueError('Actual new later reply lacks independent reach/time proof')
        x=actual_left(later)
        selected_left=x is not None and req and req['selected_index'] is not None and req['selected_index']<3
        target_group=later['selection']['stratum'] if selected_left else None
        return dict(id=c['id'],role=role,exact_initial=h,previous_own_award=event,prefix=limit,card=c,shot=r['shot'],
                    controls=issued,positions=pos,events=events,native_score=audit(events,opening_side=1),later=later,
                    far_reports=[k for k in a.partner.reports if k['leg']==1],
                    actual_left=x,shaped_left=bool(selected_left),band=target_group,cpu_s=process_time()-st)


def sample(rows,kind):
    bins={r:Counter() for r in ('old','new')}; attained=[]
    for r in rows:
        k=r['role']; b=bins[k]; b['observations']+=1
        submitted=r.get('previous_own_award') is not None
        b['genuine_feed']+=submitted
        if not submitted:continue
        got=r.get('later'); b['later_legal_delivery']+=got is not None
        b['failed_far_on_legal_feed']+=got is None
        b['left_any']+=r['actual_left'] is not None
        b['left_shaped']+=r['shaped_left']
        if got:
            b['strict_true_low_left']+=got['tt324']['low_overlap']=='left'
            b['active_contact_censors_remaining']+=got['tt324']['contact_censors_remaining_depth']
        if k=='new' and r['shaped_left']:attained.append((r['id'],r['band'],r['actual_left']))
    dims=np.ptp([d[2] for d in attained],axis=0).tolist() if attained else [0,0,0]
    stat={k:dict(v) for k,v in bins.items()}; new=bins['new']; old0=bins['old']
    ok=(len(attained)>=3 and len({r[1] for r in attained})>=2 and (dims[1]>=.12 or dims[0]>=.055))
    if kind=='held':ok=ok and new['genuine_feed']>=5 and new['left_shaped']-old0['left_shaped']>=2
    return dict(observations=stat,actual_varied_attained=attained,actual_span_xyz=dims,opens=bool(ok))


def test_cal():
    p=checked(); d=_read(old.FROZEN); ledger=[]; prior=_read(old.COMMISSION)['rows']
    def point(doc,i):return next(r for r in doc['rows'] if r['shot']['id']==i)
    if CAL.exists():raise ValueError('Do not rerun the stored later supply pair')
    for q in p['calibration_cases']:
        c=q['card'];r=dict(point(d,c['id']),tt324_first_law='low'); a=paid_prefix(r)
        e=next(v for v in prior if v['id']==c['id'] and v['forced_component']=='left'); rec=e['later']; xi=actual_left(rec)
        ledger.append(dict(id=c['id'],role='old',previous_own_award=a[0],later=rec,actual_left=xi,shaped_left=False,
                           reference_tape=_hash(old.COMMISSION),source_branch_key=[c['id'],'left']))
        w=reissue(p,r,c,'new',a);ledger.append(w);print('TT326 calibration',c['id'],w['actual_left'],w['band'],flush=True)
    result=sample(ledger,'calibration');_write(CAL,dict(protocol=_hash(PLAN),result=result,rows=ledger))
    print('TT326 calibration gate',result,flush=True)


def frozen_prefixes(p):
    pfx=ROOT/'held-stock-prefix.json.gz'; local=ROOT/'held-stock-prefix-plan.json'; selected=p['fresh']
    rp=dict(assessment=selected,shots=p['fresh_shots'],cap=2,parent=_hash(PLAN))
    if local.exists() and _read(local)!=rp:raise ValueError('Fresh ordinary prefix roster changed')
    if not local.exists():_write(local,rp)
    def shots(path):
        if Path(path)!=g.FEEDS:raise ValueError('Unexpected stock release data')
        return {int(i):v for i,v in rp['shots'].items()}
    with (patch.object(g.MP,'measured_launches',shots),patch.object(g,'checked',lambda:rp),patch.object(g,'CAP',2),
          patch.object(OP,'portfolio',old.ORDINARY),old.driver.enabled()):
        g.evaluate(role='tt326-unseen-ordinary-prefix',plan=local,path=pfx,source=old.SOURCE,draw_count=len(selected))
    d=_read(pfx)
    if len(d['rows'])!=len(selected) or d['cards']!=selected:raise ValueError('Incomplete source validation')
    return d


def held():
    p=checked();d0=_read(CAL)
    if d0['protocol']!=_hash(PLAN) or not d0['result']['opens']:
        raise ValueError('Prespecified development supply gate closed')
    if TEST.exists():raise ValueError('Cannot retest independent physical later feeds')
    d=frozen_prefixes(p);rows=[]
    for c,r in zip(d['cards'],d['rows'],strict=True):
        use=dict(r,tt324_first_law='ordinary');start=paid_prefix(r)
        for role in ('old','new'):
            if start is None:
                rows.append(dict(id=c['id'],role=role,previous_own_award=None,
                                 actual_prefix_score=[r['score']['learner'],r['score']['opponent']],
                                 no_own_legal_score_to_feed=True));continue
            q=reissue(p,use,c,role,start)
            rows.append(q); print('TT326 fresh held supply',c['id'],role,q['actual_left'],q['band'],flush=True)
    stat=sample(rows,'held')
    _write(TEST,dict(protocol=_hash(PLAN),source=_hash(ROOT/'held-stock-prefix.json.gz'),result=stat,rows=rows))
    print('TT326 separate fresh later-feed gate',stat,flush=True)
    if stat['opens']:
        _write(NEW,dict(source_plan=_hash(PLAN),calibration=_hash(CAL),fresh=_hash(TEST),
                        gate_open=True,law='tt326-independent-supported-left-low-right-wide-mixture'))


def course(stage,role='trained'):
    p=checked(); new=_read(NEW);
    if not new['gate_open'] or new['calibration']!=_hash(CAL) or new['fresh']!=_hash(TEST):
        raise ValueError('Not commissioned on both component and new actual later feed')
    live=stage=='live'; layout=p if live else p['assessment'][stage]; cards=p['practice'] if live else layout['assessment']
    pfile=ROOT/(stage+'-plan.json'); pm=dict(cap=p['cap'],assessment=cards,practice=cards,shots=layout['shots'],source_plan=_hash(PLAN),
                                           teacher=new['law'],dose=10**8,min_practice_starts=12)
    if pfile.exists() and _read(pfile)!=pm:raise ValueError('A joined original physical assessment changed')
    if not pfile.exists():_write(pfile,pm)
    after=ROOT/'live.json.gz'; path=after if live else ROOT/(stage+'-'+role+'.json.gz')
    if not live and (_read(GATE)['tape']!=_hash(after) or _read(GATE)['complete_n']!=12):
        raise ValueError('Expected actually attained continuous FIFO bank')
    if stage=='mixed' and not _read(ROOT/'results.json')['open_mixed']:
        raise ValueError('Preservation gate has not unlocked independent mixed assessment')
    source=old.SOURCE if live or role=='entry' else old.BASE if role=='whole' else after
    use={'live':composite,'left':old.LEFT,'right':old.FIRST.menu,'ordinary':old.ORDINARY,'mixed':composite_mixed_assess}[stage]
    def measurements(path):
        if Path(path)!=g.FEEDS:raise ValueError('Changed measured source')
        return {int(i):v for i,v in pm['shots'].items()}
    frozen=g.MP.play; initial={q['card']['id']:q['incoming_sha256'] for q in old.reference.checked(old.reference.PLAN)['first']}
    def check_game(*a,**kw):
        r=frozen(*a,**kw); c=a[7]
        if any(q['portfolio']!=use(c,q['leg']) for q in r['placements']['requested']):
            raise ValueError('Unsealed candidate path received')
        if live and (not r['placements']['delivered'] or arrival(r['events'],r['placements']['delivered'][0])!=initial[c['id']]):
            raise ValueError('Later-law replacement altered the actual unchanged opener')
        return r
    with (patch.object(g.MP,'measured_launches',measurements),patch.object(g.MP,'play',check_game),patch.object(g,'checked',lambda:pm),
          patch.object(g,'FORKS',()),patch.object(g.active,'Trace',old.Trace),patch.object(OP,'portfolio',use),old.driver.enabled()):
        g.evaluate(role=f'tt326-{stage}-{role}',plan=pfile,path=path,source=source,draw_count=len(cards),live=live)
    d=_read(path)
    if (d['cards']!=cards or len(d['rows'])!=len(cards) or d['carry_sha256']!=_hash(source)
             or d['plan_sha256']!=_hash(pfile) or d['checkpoint_sha256']!=_hash(g.weights(path))):
        raise ValueError('Wrong actual continuous FIFO boundary')
    if live:
        s=p['starting_bank']
        for r in d['rows']:
            if r['memory']['before']!=s:raise ValueError('Learning state reset during practice')
            s=r['memory']['after']
        _write(GATE,dict(protocol=_hash(PLAN),tape=_hash(path),npy=_hash(g.weights(path)),hash=s,complete_n=len(cards)))


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('stage',choices=('seal','calibration','held','live','left','right','ordinary','mixed'))
    s.add_argument('role',choices=('trained','whole','entry'),default='trained',nargs='?');k=s.parse_args()
    if k.stage=='seal':seal()
    elif k.stage=='calibration':test_cal()
    elif k.stage=='held':held()
    else:course(k.stage,k.role)
