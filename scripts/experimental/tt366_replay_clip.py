"""Time-aligned native comparison around the new 11725 fourth-ball return."""
from contextlib import ExitStack, closing
from pathlib import Path
from subprocess import PIPE, Popen

import numpy as np
from PIL import Image, ImageDraw

from . import tt366_harvest_right_transfer as t
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt29_vision_replay import ArmClearance, clearance_final, label, mujoco, start_renderer
from .tt4_transfer_trial import _hash, _read, _write

ID=11725
LEG=3
W,H=1648,702
VIEW=(795,596)
FPS=30
ROOT=t.ROOT/'media'


def start(source,scope):
    d,r,c=t.compare.archived(Path(source),ID)
    scope.enter_context(t.local.exact.h.old.base.native.centered(d['ready']))
    a=scope.enter_context(closing(t.local.OP.arena()))
    full=scope.enter_context(closing(t.local.OP.arena(detail='cad')))
    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
    a.sample_clearance(True)
    guard=ArmClearance(full.model,tolerance=0.)
    shadow=mujoco.MjData(full.model)
    a._cad_reader=guard,shadow
    renderer=scope.enter_context(closing(start_renderer(a)))
    return dict(arena=a,guard=guard,shadow=shadow,row=r,renderer=renderer,
                path=Path(source),far=np.zeros(5),end=False)


def value(a):return audit(a.events,opening_side=1)['learner']


def frame(panes,clock,phase):
    scene=Image.new('RGB',(W,H),'#111b22');draw=ImageDraw.Draw(scene)
    label(scene,(22,12),'Same fourth incoming ball, two different outcomes',28,bold=True)
    label(scene,(1115,21),f'{clock:05.2f} s  |  {phase}',16,color='#b8cbd3')
    data=[(18,'Before practice','#bdd0d8'),(835,'After six high-variety games','#79ddb3')]
    for row,(x,title,ink) in zip(panes,data,strict=True):
        a=row['arena'];count=value(a)
        box=Image.fromarray(a.render_broadcast(row['renderer'])).resize(VIEW,Image.Resampling.LANCZOS)
        draw.rounded_rectangle((x,56,x+795,94), radius=6, fill='#20303b')
        label(scene,(x+13,62),title,21,bold=True,color=ink)
        status=f'{count} legal SO-101 returns'
        if row['end'] and count==3:status+='  •  no contact'
        label(scene,(x+420,66),status,16,color=ink)
        scene.paste(box,(x,99))
    return scene


def render():
    d=_read(t.RESULT)
    replay=next(r for r in d['roles']['carried'] if r['case']['release']==ID and r['case']['leg']==LEG)
    if not replay['powered_exact_gain'] or replay['entry_target']['touched']:
        raise ValueError('The compared return must genuinely be an exact untouched-to-paid conversion')
    older=Path(replay['case']['source']);newer=Path(replay['active']['source_actions'][0])
    base_row=t.compare.archived(older,ID)[1];new_row=t.compare.archived(newer,ID)[1]
    o=t.compare.offers(new_row);previous=t.local.exact.h.high.later.feed_prefix(replay['case']['card'],new_row,LEG)
    aw=previous['previous_own_legal_award']['time'];far=o[LEG]['far_contact']['time'];b=o[LEG]['near_bounce']['time']
    returned=next(e['time'] for e in new_row['events'] if e['kind']=='legal_return' and e['side']==1 and e['time']>b)
    answer=o[LEG+1]['near_bounce']['time']
    t0=int(np.floor((aw-.19)*FPS))*2;limit=int(np.ceil((answer+.20)*FPS))*2
    ROOT.mkdir(exist_ok=True,parents=True);out=ROOT/'11725-same-fourth-ball.mp4'
    receipt=ROOT/'11725-comparison.json'
    f=Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
             '-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','1','-crf','19','-pix_fmt','yuv420p',
             '-movflags','+faststart',str(out)],stdin=PIPE)
    frames=0;rows=[]
    try:
        with ExitStack() as life:
            life.enter_context(t.local.DRIVER.enabled())
            panes=[start(z,life) for z in (older,newer)]
            end=max(len(r['row']['actions']) for r in panes)
            for j in range(end):
                if t0<=j<=limit and j%2==0:
                    tsec=j*t.local.DT
                    phase=('Shared previous play' if tsec<far else 'Exact incoming' if tsec<b else
                           'Fourth incoming received' if tsec<returned else 'New legal return' if tsec<answer else
                           'Powered reply landed')
                    f.stdin.write(frame(panes,tsec,phase).tobytes());frames+=1
                for row in panes:
                    if j>=len(row['row']['actions']):row['end']=True;continue
                    row['arena'].exchange(row['row']['actions'][j],row['far'])
            for entry in panes:
                a,r=entry['arena'],entry['row'];actual=a.point_placements();score=audit(a.events,opening_side=1)
                clear=clearance_final(a,entry['guard'],entry['shadow'])
                if (digest_json(a.events)!=digest_json(r['events']) or digest_json(actual)!=digest_json(r['placements'])
                        or digest_json(score)!=digest_json(r['score']) or clear['penetration_samples']
                        or clear['samples']!=round(a.data.time/a.model.opt.timestep)+1):
                    raise ValueError('Independent full native score, placement or CAD verification failed')
                rows.append(dict(source=str(entry['path']),source_sha256=_hash(entry['path']),
                                 events_sha256=digest_json(a.events),placements_sha256=digest_json(actual),
                                 signed_controls_sha256=digest_json(r['actions']),full_score=[score['learner'],score['opponent']],
                                 actual_receipt=t.local.exact.arrival(a.events,actual['delivered'][LEG]),CAD_clearance=clear))
            if rows[0]['actual_receipt']!=rows[1]['actual_receipt'] or rows[0]['actual_receipt']!=replay['case']['expect']:
                raise ValueError('Rendered selected targets do not share the real incoming flight')
    finally:
        f.stdin.close();status=f.wait()
    if status:raise RuntimeError(f'Native clip encoding failed {status}')
    _write(receipt,dict(source_protocol_sha256=_hash(t.PLAN),video_sha256=_hash(out),frames=frames,fps=FPS,
                        source_launch=ID,target_receive=LEG+1,previous_score_s=aw,far_strike_s=far,
                        incoming_legal_bounce_s=b,new_near_legal_award_s=returned,powered_reply_landed_s=answer,
                        start_s=t0*t.local.DT,final_frame_s=limit*t.local.DT,panes=rows,
                        display='Same native broadcast camera and scale. Time-aligned 30 fps crop from the actual shared '
                                'preceding score through the genuine new powered answer. The shorter pane holds at final '
                                'actual state. Both whole points independently replayed for score and geometry.'))
    print(out,frames,rows,flush=True)


if __name__=='__main__':render()
