"""Collect actual half/full coaching effects without redundant ceiling trials."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from . import tt558_practice_roster as G, tt546_public_roi as ROI
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

R=G.R;S=R.S;ROOT=G.ROOT
PLAN=ROOT/'collection-protocol.json'
ROI_RECEIPT=Path('artifacts/tt546_public_roi/stock-30hz/results.json')
SENTINEL=ROOT/'roi-parity.json'
RESULT=ROOT/'actual-credit.json'


def seal():
    p=G.seal()
    paths=[Path(__file__),G.PLAN,Path(ROI.__file__),Path(ROI.__file__).with_suffix('.cpp'),ROI_RECEIPT]
    # Native engine file is named tt546_roi_pixels.cpp.
    paths=[x for x in paths if x.is_file()]
    paths.append(Path(ROI.__file__).with_name('tt546_roi_pixels.cpp'))
    d=dict(pins={str(f):_hash(f) for f in paths},assignments_sha256=_hash(G.PLAN),
        rules='All assigned later physical TT503 cuts replay original observations and motor commands. The first fixed '
              'half branch is independently repeated with real cropped and full images; require identical signed '
              'commands, optics at cut and coaching windows, events and placements. Record any later ROI parity '
              'failure and rerun that exact assignment with the untouched renderer. One changed role cannot substitute '
              'for a missing arrival. Baseline/full/half use the same TT553 camera rig, motor limits and actual outgoing credit.',
        escalation='Half first on every assigned cut. Do not repeat a full coached shot if stock is already at its measured '
                   'credit ceiling, or if half paid and won or paid and actually obtained a next stock legal shot. '
                   'Preassigned one challenge per width runs full regardless when cut is valid. Other usable or ambiguous '
                   'half results get full if the target was actually reached. No cut/no original parity yields no empirical '
                   'treatment and never a zero anchor. Return credits are actual current (one) then next (.35).')
    if PLAN.exists() and _read(PLAN)!=d:
        raise ValueError('Different registered physical collection')
    _write(PLAN,d);return p


def output(c,role):
    return ROOT/f"{c['index']:02d}-{c['id']}-{role}.json.gz"


def physical(c,mode,roi):
    source=G.point(c['source'])
    a,(wide,rig,stride,lo,hi)=S.M.WORLD[0]
    camera=None
    old=S.MP.observed
    with ExitStack() as stack:
        # Adapter only reads already-pinned native original point. For the
        # TT551 source, this is exactly the original wrapper's point member.
        path=Path(c['source'])
        def normalize(f):
            return {'points':[source]} if Path(f)==path else _read(f)
        stack.enter_context(patch.object(R,'_read',normalize))
        if roi:
            camera=ROI.Camera(wide,rig)
            class Tracked:
                t=0
                def capture(self):
                    camera.now=self.t*a.control_dt
                    self.t+=2
                    return camera.capture()
            cam=Tracked()
            world=S.M.WORLD
            primary=[]
            def observe(vision,t,frames,q):
                x=old(vision,t,frames,q)
                if not primary:primary.append(vision)
                if primary[0] is vision:camera.set_public(x,t*a.control_dt,vision.eye.latest)
                return x
            stack.enter_context(patch.object(S.M,'WORLD',((a,(cam,rig,stride,lo,hi)),world[1])))
            stack.enter_context(patch.object(S.MP,'observed',observe))
        z=R.acquire_one(c,mode)
    z['renderer']='roi' if roi else 'full'
    if camera is not None:
        z['camera_receipt']=dict(counts=dict(camera.count),cpu_s=sum(r['cpu_s'] for r in camera.rows))
    return z


def leading_disagreement(e):
    return ('Original pupil signed prefix changes' in str(e) or
            'Reached stock prefix has different native events' in str(e))


def acquire(c,role,roi):
    receipts=[]
    for camera in (True,False) if roi else (False,):
        try:
            z=physical(c,role,camera)
            break
        except ValueError as err:
            if not leading_disagreement(err):
                raise
            receipts.append(dict(roi=camera,reason=str(err)))
    else:
        z=dict(role=role,cut=None,usable=False,changed_clocks=0,
               graded=None,original=R.pair_result(G.point(c['source']),c['leg']),
               failure='exact-source-prefix-incompatible')
    return dict(z,failed_renderer_attempts=receipts,collection_sha256=_hash(PLAN),
                exact_original_source_sha256=_hash(Path(c['source'])))


def parity(c):
    full=acquire(c,'half',False)
    roi=acquire(c,'half',True)
    fields=('actions','events','placements','cut','public_issued','original','graded')
    eq={k:k in full and k in roi and digest_json(full[k])==digest_json(roi[k]) for k in fields}
    advance=bool(all(eq.values()) and full.get('cut') and roi['renderer']=='roi' and roi.get('camera_receipt'))
    _write(SENTINEL,dict(collection_sha256=_hash(PLAN),index=c['index'],id=c['id'],fields=eq,
        rendered_on_original_full=full.get('cpu'),rendered_on_roi=roi.get('cpu'),roi=roi.get('camera_receipt'),
        advance=advance,prefix=full.get('cut'),original_source_sha256=_hash(Path(c['source']))))
    _write(output(c,'half'),roi if advance else full)
    return advance


def ceiling(r):
    return bool(r and r['legal'] and (r['won'] or r['powered'] and r['next_legal'] is True))


def escalation(c,half):
    if half.get('cut') is None:return 'no-verified-cut',False
    if c['force_full_audit']:return 'preassigned-ceiling-audit',True
    if ceiling(half['original']):return 'original-outcome-at-credit-ceiling',False
    if half['usable'] and ceiling(half['graded']):return 'half-outcome-at-credit-ceiling',False
    return 'more-known-credit-available-or-uncertain',True


def read_branch(c,role):
    f=output(c,role);b=_read(f)
    if (b['collection_sha256'],b['exact_original_source_sha256'])!=(_hash(PLAN),_hash(Path(c['source']))):
        raise ValueError('Resumed branch provenance changed')
    return b


def decide(c,H,F=None):
    reason,ask=escalation(c,H)
    if ask!=(F is not None):
        raise ValueError('Invalid actual coaching escalation')
    branches={'half':H}|({'mentor':F} if F is not None else {})
    if F and F['cut'] is not None and H['cut']!=F['cut']:
        raise ValueError('Alternate actions did not start from the same public body and ball')
    a=H['original'];changes={}
    for role,v in branches.items():
        usable=bool(v['usable'] and v['changed_clocks'])
        changes[role]=dict(delta=R.compare(a,v['graded']) if usable else None,
                           actual=v.get('graded'),usable=v['usable'],changed=v['changed_clocks'],
                           cpu=v.get('cpu',0.),cut=v['cut'] is not None,
                           branch_sha256=_hash(output(c,role)))
    return dict(case=c,stock=a,options=changes,escalation=reason,full_run=ask)


def run(core):
    p=seal();rows=[]
    with S.C.speed.fast_court():
        R.mentor.worker([core],'teacher')
        if not SENTINEL.exists():
            fast=parity(p['assignments'][0])
            print('TT558 actual optical parity',fast,flush=True)
        else:
            d=_read(SENTINEL)
            if d['collection_sha256']!=_hash(PLAN):raise ValueError('Incompatible renderer parity')
            fast=d['advance']
        for c in p['assignments']:
            f=output(c,'half')
            if not f.exists():_write(f,acquire(c,'half',fast))
            H=read_branch(c,'half');why,extra=escalation(c,H);F=None
            if extra:
                f=output(c,'mentor')
                if not f.exists():_write(f,acquire(c,'mentor',fast))
                F=read_branch(c,'mentor')
            z=decide(c,H,F);rows.append(z)
            _write(RESULT,dict(collection_sha256=_hash(PLAN),rows=rows,complete=len(rows)==len(p['assignments'])))
            print('TT558',c['index'],c['id'],c['leg'],c['width'],c['depth'],why,
                  {k:(v['delta'],v['changed'],round(v['cpu'],2)) for k,v in z['options'].items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--core',type=int,default=1)
    run(p.parse_args().core)
