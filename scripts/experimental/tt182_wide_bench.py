"""Qualify exact detector support from the ordinary wide stereo projection."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt167_body_benchmark as ordinary
from . import tt182_sparse_depth as opt
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_fast_camera import StereoRenderer
from .tt54_packed_stereo import PackedStereo
from .tt54_training_speedups import enabled
from .tt37_opponent import draw

ROOT=Path('artifacts/tt182_wide_budget')
PLAN,SCREEN,LIVE=(ROOT/x for x in ('protocol.json','screen.json','paired.json.gz'))
MP,COURSE,SEASON=ordinary.mpc,ordinary.course,ordinary.season
ORDER=(('ordinary',0),('support',0),('support',1),('ordinary',1))


def seal():
    d=_read(ordinary.SOURCE)
    cases=[6,19,27]; candidate=[i for i,r in enumerate(d['rows'][8:32],8)
               if i not in cases and r['events'][-1]['kind']=='point' and 190<=len(r['actions'])<=420]
    full=[min(candidate,key=lambda i:abs(len(d['rows'][i]['actions'])-315))]
    full += [min([i for i in candidate if i not in full],key=lambda i:abs(len(d['rows'][i]['actions'])-315))]
    files=(ordinary.SOURCE, Path(__file__),Path(opt.__file__),Path(opt.__file__).with_suffix('.cpp'),
           SEASON.CARRY,SEASON.CARRY.with_suffix('').with_suffix('.npz'),MP.BANK,COURSE.OPTIC,SEASON.fresh.RISK)
    p=dict(schema='tt182-global-chroma-support-1',pins={str(p):_hash(p) for p in files},
            archived=[dict(index=i,id=d['cards'][i]['id'],clocks=min(180,len(d['rows'][i]['actions']))) for i in cases],
            live=[dict(index=i,id=d['cards'][i]['id'],source_clocks=len(d['rows'][i]['actions'])) for i in full],
            order=ORDER,nice=5,
            optical_boundary='Only fixed unregistered ordinary30Hz wide stereo with standard integer-orange detection, 60Hz commands. Preserve whole-frame component support. Sparse arrays are detector carriers and never full photo exports. Render entire real scene exactly as stock. Restrict only native depth readback using exhaustive whole-frame rendered RGB, never body or ball state. Global ordinary work if unsupported or broad RGB support.',
            archive_gate='Every rendered mask and all causal ordinary pursuit packets bit-identical. Real limited-read usage >0.95 and at least 12% aggregate camera CPU saving before deploying to native whole points.',
            live_gate='Both held release pairs preserve identical mask digests, action/event/placement/score and search/motor/memory receipts, real opponent law, final checkpoint bytes. Need positive reduction in each pair and at least 5% aggregate loop CPU benefit to recommend opt-in; no claim of hardware timing.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['pins'].items()):raise ValueError('Sealed source changed')
    if os.getpriority(os.PRIO_PROCESS,0)!=p['nice']:raise ValueError('Use registered nice priority')
    return p


def lifecycle(cam):
    cam.renderer._gl_context.make_current();cam.close()


def vision(arena):
    rig=MP.resources.__globals__['Rig'].from_arena(arena)
    if rig.reference:raise ValueError('Unsupported silhouette consumer')
    eye=MP.Vision(rig,arena.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,COURSE.OPTIC)
    return eye


def finitebytes(x):return None if x is None else np.asarray(x).tobytes()


def screen():
    plan=checked();d=_read(ordinary.SOURCE);rows=[];sample=sha256()
    with enabled(),MP.centered(d['ready']):
        a=MP.arena();a.streams=('left','right');stock=PackedStereo(a);alt=opt.DetectorStereo(a)
        try:
            if stock.hardware is None or alt.sample is None:raise ValueError('Unreviewed readback hardware')
            for c in plan['archived']:
                t0=process_time(); i=c['index']; old=d['rows'][i]; card=d['cards'][i]
                a.launch(old['shot'],card=card);a.partner.reset(seed=card['seed'])
                eyes=[vision(a),vision(a)];cams=(stock,alt);t=[0.,0.];vision_times=[0.,0.];exp=0
                pixels=alt.region_pixels;used=alt.sparse; fall=alt.full
                for k,u in enumerate(old['actions'][:c['clocks']]):
                    frame=[None,None]; v=[None,None]
                    if k%2==0:
                        order=(0,1) if exp%2==0 else (1,0)
                        for j in order:
                            ts=process_time();frame[j]=cams[j].capture();t[j]+=process_time()-ts
                        exp+=1
                        for name in ('left','right'):
                            x,y=(opt.orange(image[name]) for image in frame)
                            if not np.array_equal(x,y):raise ValueError(f'Changed a global mask pixel at {c["id"]} {k} {name}')
                            sample.update(np.packbits(x).tobytes())
                    q=a.joints
                    for j,e in enumerate(eyes):
                        ts=process_time();v[j]=MP.observed(e,k,frame[j],q);vision_times[j]+=process_time()-ts
                    if finitebytes(v[0])!=finitebytes(v[1]):raise ValueError('Causal public motion changed')
                    a.exchange(u,MP.FAR_COMMAND)
                row=dict(id=c['id'],controls=c['clocks'],pairs=exp,camera_cpu=t,vision_cpu=vision_times,
                         sparse_pairs=alt.sparse-used,broad_fallbacks=alt.full-fall,depth_pixels=alt.region_pixels-pixels,
                         total_cpu=process_time()-t0)
                rows.append(row); print('TT182 prefix',row,flush=True)
            sums=np.asarray([r['camera_cpu'] for r in rows]).sum(0)
            sparse=sum(r['sparse_pairs'] for r in rows)/sum(r['pairs'] for r in rows)
            gain=1-sums[1]/sums[0]
            _write(SCREEN,dict(protocol=_hash(PLAN),mask_sha256=sample.hexdigest(),exact=True,rows=rows,
                        camera_cpu=sums.tolist(),camera_reduction_fraction=gain,sparse_fraction=sparse,
                        go_full=bool(sparse>.95 and gain>=.12)))
            print('TT182 prefix gain',gain,'sparse',sparse,'whole gate',sparse>.95 and gain>=.12,flush=True)
        finally:
            for cam in (alt,stock):lifecycle(cam)
            a.close()


class Tape:
    def __init__(self):
        self.mask=sha256();self.public=sha256();self.camera_cpu=0.;self.audit_cpu=0.
    def camera(self, capture):
        def run():
            t=process_time();f=capture();self.camera_cpu+=process_time()-t
            t=process_time()
            for name in ('left','right'):self.mask.update(np.packbits(opt.orange(f[name])).tobytes())
            self.audit_cpu+=process_time()-t
            return f
        return run
    def observed(self, call):
        def run(*a,**kw):
            x=call(*a,**kw)
            t=process_time();self.public.update(b'0' if x is None else x.tobytes());self.audit_cpu+=process_time()-t
            return x
        return run


def live():
    p=checked();g=_read(SCREEN)
    if g['protocol']!=_hash(PLAN) or not g['go_full']:raise ValueError('Did not earn physical timing')
    out=_read(LIVE) if LIVE.exists() else dict(protocol=_hash(PLAN),prefix=_hash(SCREEN),rows=[])
    d=_read(ordinary.SOURCE);carry=_read(SEASON.CARRY);rank=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))
    with np.load(MP.BANK) as saved:raw=MP.DeepField(saved,'local')
    result=('actions','events','placements','score','searches','memory','motor_audit')
    with enabled(),MP.centered(d['ready']):
        for j,(mode,which) in enumerate(p['order'][len(out['rows']):],len(out['rows'])):
            i=p['live'][which]['index'];c=d['cards'][i];r0=d['rows'][i];a=MP.arena()
            cam,rig,stride,lo,hi=MP.resources(a)
            if mode=='support':
                lifecycle(cam);cam=opt.DetectorStereo(a)
                if cam.sample is None or rig.reference:raise ValueError('Unreviewed renderer or sensor host')
            with patch.object(MP,'Fragments',lambda b,e:ordinary.Carried(b,e,practice=[COURSE.PRACTICE],held={c['id']})):
                actor=SEASON.Player(MP.BANK,raw,coverage=rank,variant='elastic',budget=28)
            try:
                COURSE.resume(actor,SEASON.CARRY.with_suffix('').with_suffix('.npz'),carry)
                audit=Tape()
                with patch.object(cam,'capture',audit.camera(cam.capture)), patch.object(MP,'observed',audit.observed(MP.observed)):
                    t=process_time();w=monotonic();r=MP.play(a,cam,rig,stride,lo,hi,d['ready'],c,r0['shot'],raw,actor,COURSE.OPTIC,'live',240)
                    cpu=process_time()-t;w=monotonic()-w
                if r['events'][-1]['kind']!='point' or any(v['draw']!='random' or v['target']!=list(draw(c,jj,'random',None)[0])
                        for jj,v in enumerate(r['placements']['requested'])):
                    raise ValueError('Did not finish ordinary real point')
                temp=ROOT/f'.bank-{j}.npz';memory=COURSE.save(actor,temp);temp.unlink()
                row=dict(mode=mode,case=which,id=c['id'],row=r,
                    event_hashes={k:digest_json(r[k]) for k in result},mask_sha256=audit.mask.hexdigest(),public_sha256=audit.public.hexdigest(),
                    checkpoint_sha256=memory,camera_cpu=audit.camera_cpu,audit_cpu=audit.audit_cpu,
                    whole_cpu=cpu-audit.audit_cpu,wall=w,backend=None if mode=='ordinary' else dict(sparse=cam.sparse,broad=cam.full,actual_fallbacks=cam.true_fallbacks))
                other=[x for x in out['rows'] if x['case']==which]
                if other and any(row[k]!=other[0][k] for k in ('event_hashes','mask_sha256','public_sha256','checkpoint_sha256')):
                    raise ValueError('Failed exact play, learning, or vision parity')
                out['rows'].append(row);out['complete']=len(out['rows'])==len(p['order']);_write(LIVE,out)
                print('TT182 whole',c['id'],mode,len(r['actions']),r['score']['learner'],row['whole_cpu'],row['camera_cpu'],flush=True)
            finally:
                actor.close();lifecycle(cam);a.close()


if __name__=='__main__':
    pa=ArgumentParser(description=__doc__);pa.add_argument('mode',choices=('seal','screen','live'))
    globals()[pa.parse_args().mode]()
