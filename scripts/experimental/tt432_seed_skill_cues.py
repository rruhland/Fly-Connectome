"""Preserve useful training-only maps and compare their factual public opening cues."""
from multiprocessing import Value

import numpy as np

from . import tt432_multireturn_feedback as t
from .tt4_transfer_trial import _hash,_read,_write

TARGETS=(3866,15386,10410)
OPT=np.array([.16,.12,.13,.75,.62,2.6])
BODY=np.array([.23,.38,.55,.55,.45,.10])


def at_cue(rows):
    prev=None
    for tick,x,q,ref,*_ in rows:
        if t.old.can_latch(x):
            rate=np.zeros(6) if prev is None else np.asarray(q)-prev
            return dict(tick=tick,camera=list(x),q=list(q),ref=list(ref),dq=rate.tolist(),
                        family=t.old.family(x))
        prev=np.asarray(q)
    return None


def new_observation(case,record):
    import os
    core=sorted(os.sched_getaffinity(0))[-1]
    t.world_init([core],Value('i',0))
    a,r,p,docs,_=t.WORLD;cam,rig,stride,lo,hi=r; card=case['card']
    a.launch(case['shot'],card=card);a.partner.reset(seed=card['seed'])
    eye=t.MP.Vision(rig,a.control_dt,raw=True);eye.eye=t.MP.LearnedOptics(eye.eye,t.G.COURSE.OPTIC)
    ref=p.home.copy();p.begin();stream=[]
    for tick,rc in enumerate(record['actions']):
        q=a.joints.copy();x=t.MP.observed(eye,tick,cam.capture() if tick%2==0 else None,q)
        x0=None if x is None else x.tolist()
        stream.append([tick,x0,q.tolist(),ref.tolist()])
        u,_,_=p.command(x,q,ref,stride,lo,hi)
        if not np.array_equal(u,rc):raise ValueError('Did not reobserve the acquired actual unchanged public prefix')
        z=a.exchange(u,t.MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        if t.old.can_latch(x0) or z[2] or z[3]:break
    if at_cue(stream) is None:raise ValueError('No factual camera gate on this native practice point')
    return dict(cue=at_cue(stream),prefix_clocks=len(stream),public=stream)


def compare():
    p=t.enroll();bpath=t.ROOT/'starting-controls.json.gz';don=_read(bpath)['rows'];z={q['id']:q for q in don}
    cases={q['id']:q for phase in [*p['practice_batches'],p['validation']] for q in phase}
    docs={k:_read(v) for k,v in t.ARCHIVE.items()}
    cues={};new=None
    for i,q in cases.items():
        if q['archive'] is not None:
            r=docs[q['archive']]['rows'][q['j']];v=at_cue(r['tt386']['sensor'])
        elif i==15386:
            new=new_observation(q,z[i]);v=new['cue']
        else:continue
        if v is not None:cues[i]=dict(**v,archive=q['archive'],archival_baseline_open=z[i]['opening_paid'],
                                      archival_baseline_total_in_training_cut=z[i]['own'])
    def dist(a,b):
        return dict(optical_scaled=float(np.linalg.norm((np.asarray(a['camera'])-b['camera'])/OPT)),
                    encoder_scaled=float(np.linalg.norm((np.asarray(a['q'])-b['q'])/BODY)),
                    encoder_absolute_q_norm_rad=float(np.linalg.norm(np.asarray(a['q'])-b['q'])))
    rel={}
    for i in TARGETS:
        nei=[dict(id=j,paid=q['archival_baseline_open'],**dist(cues[i],q)) for j,q in cues.items() if j!=i]
        rel[str(i)]=dict(measured=cues[i],paired={str(j):dist(cues[i],cues[j]) for j in TARGETS if j!=i},
                         nearest_archival_paid=sorted((q for q in nei if q['paid']),key=lambda q:q['optical_scaled'])[:4],
                         nearest_archival_fault=sorted((q for q in nei if not q['paid']),key=lambda q:q['optical_scaled'])[:4])
    fit={}
    for g,ident in ((5,15386),(6,3866)):
        file=t.ROOT/f'generation-{g}.json.gz';d=_read(file);el=d['trials'][d['elite'][0]]
        target=next(r for r in el if r['id']==ident)
        if target['exact_opening']!=z[ident]['exact_opening'] or target['stop']!='five_and_powered' or z[ident]['own']:
            raise ValueError('The frozen physical five-return seed no longer matches the earned practice witness')
        match=next(v for v in d['validation'] if v['id']==10410)
        state=dict(label='training-only seed, not protected for unrestricted full matches',
                   origin_generation=g,protocol=_hash(t.PLAN),training_tape_sha256=_hash(file),
                   original_feedback=_hash(t.old.source.BASE),weights=d['chosen'],
                   demonstrated_case=dict(id=ident,own=target['own'],answer=target['power'],
                                          same_opening_sha256=target['exact_opening']),
                   earlier_paid_case_loss=dict(id=10410,own=match['own'],opening_paid=match['opening_paid'],
                                               opening_sha256=match['exact_opening']))
        _write(t.ROOT/f'development-seed-g{g}.json',state);fit[f'g{g}']=state
    out=dict(protocol=_hash(t.PLAN),starting_controls=_hash(bpath),published_seed_maps=fit,
             noncausal_summary='Only original causal first-cue stereo and encoder values, compared retrospectively. '
                               'Neither this map nor seed-case labels were used in training or candidate selection. '
                               'Candidate IDs are evidence references, not runtime inputs.',
             scale_optical=OPT.tolist(),scale_body=BODY.tolist(),comparisons=rel,
             sample=sorted(cues),reobserved_new_prefix=new)
    _write(t.ROOT/'seed-skill-cues.json',out);return out


if __name__=='__main__':compare()
