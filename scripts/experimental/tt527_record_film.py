"""The complete release 10644 win-carry streak, filmed from native signed actions."""
from argparse import ArgumentParser
from bisect import bisect_right
from contextlib import closing
from pathlib import Path
import json
import os
from subprocess import PIPE, Popen, check_output
from time import monotonic, process_time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from . import tt527_shadow_replication as study,tt462_streak_witness as audit
from .tt29_rally_physics import mujoco
from .tt29_vision_replay import font
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

STREAM=14
SOURCE=study.ROOT/f'streak-{STREAM:02d}-shadow.json.gz'
MOVIE=study.ROOT/'record-39-native.mp4'
PROOF=study.ROOT/'record-39-film-proof.json'
W,COURT,HEADER,FOOTER=960,540,100,68
HEIGHT=COURT+HEADER+FOOTER
FPS=30
END_HOLD=36
BG='#101e2a';TEXT='#edf4f6';LIGHT='#aabfc9';MINT='#8fefc0'

def frame(view,p,index,now,total,local,ended=False):
    img=Image.new('RGB',(W,HEIGHT),BG);img.paste(Image.fromarray(view),(0,HEADER))
    d=ImageDraw.Draw(img)
    d.text((25,13),'Direct arm vs reactive opponent',font=font(30,True),fill=TEXT)
    d.text((26,62),'HELD RECORD 10644   /   REAL-TIME SIMULATION REPLAY',font=font(15,True),fill=LIGHT)
    d.line((674,15,674,85),fill='#416070',width=1)
    d.text((696,22),f'{total:02d}',font=font(52,True),fill=MINT)
    d.text((786,29),'LEGAL ARM',font=font(15,True),fill=TEXT)
    d.text((786,54),'RETURNS',font=font(15,True),fill=TEXT)
    y=HEADER+COURT
    d.text((24,y+10),f'POINT {index+1} OF 2   /   SERVE {p["card"]["id"]}',font=font(15,True),fill=LIGHT)
    if ended:
        status='Opponent misses  ·  36 returns carry to the next serve' if index==0 else 'Arm faults  ·  Streak ends at 39'
        status_color=MINT if index==0 else '#ffc9a8'
    elif index==1 and now<2.5:
        status='New serve  ·  Streak resumes from 36'
        status_color=MINT
    else:
        status='Recorded signed joint commands'
        status_color=TEXT
    d.text((24,y+35),status,font=font(18,True),fill=status_color)
    d.text((W-24,y+10),f'{local:02d} IN THIS POINT',anchor='rt',font=font(15,True),fill=LIGHT)
    stamp=f'{now:05.2f} s  ·  final frame' if ended and index==1 else f'{now:05.2f} s  ·  point time'
    d.text((W-24,y+36),stamp,anchor='rt',font=font(16,False),fill=TEXT)
    return img

def codec(path):
    args=['ffprobe','-v','error','-select_streams','v:0','-show_entries',
          'stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames:format=duration,size','-of','json',str(path)]
    return json.loads(check_output(args))

def render(core,preview=None):
    if core is not None:os.sched_setaffinity(0,{core})
    p=study.check();d=_read(SOURCE);prior=study.prior;T=prior.T;M=T.M;stats=[]
    source_hash=_hash(SOURCE);plan_hash=_hash(study.PLAN)
    if d['role']!='shadow' or d['plan_sha256']!=plan_hash or not d['complete'] or d['returns']!=39:
        raise ValueError('The expected complete held shadow streak is absent')
    if prior.MATCH.verify_stream(d,p,STREAM)!=39 or len(d['points'])!=2:
        raise ValueError('The sealed streak does not contain exactly two authorized physical points')
    if [(q['card']['id'],q['opening_count'],q['closing_count'],q['reason']) for q in d['points']]!=[
            (10644,0,36,'opponent_miss'),(14088,36,39,'arm_fault')]:
        raise ValueError('Wrong measured record or carry')
    ready=_read(T.C.NEAR.source.PLAN)['ready']
    part=MOVIE.with_suffix('.tmp.mp4');encoder=None;total_frames=0;started=monotonic();cpu=process_time()
    try:
        with (T.C.speed.fast_court(),M.C.speed.enabled(),T.MP.centered(ready),
              patch.object(M.C.core,'draw',T.C.plan.DRAW),T.C.NEAR.local.partner.enabled([]),
              closing(M.C.core.arena()) as arena):
            q=arena.model.vis.global_;q.offwidth=max(W,q.offwidth);q.offheight=max(COURT,q.offheight)
            arena.model.vis.quality.offsamples=0
            with closing(mujoco.Renderer(arena.model,height=COURT,width=W)) as renderer:
                if preview is not None:
                    q=d['points'][0];arena.launch(q['shot'],card=q['card']);arena.partner.reset(seed=q['card']['seed'])
                    frame(arena.render_broadcast(renderer),q,0,float(arena.data.time),0,0).save(preview)
                    return
                encoder=Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pixel_format','rgb24',
                    '-s',f'{W}x{HEIGHT}','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264',
                    '-preset','veryfast','-crf','24','-threads','1','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(part)],stdin=PIPE)
                for j,q in enumerate(d['points']):
                    arena.launch(q['shot'],card=q['card']);arena.partner.reset(seed=q['card']['seed'])
                    times=q['counted_times'];begin_frame=total_frames;cmds=q['actions']
                    if j!=arena.launches-1 or abs(arena.control_dt-1./60.)>1.e-9:
                        raise ValueError('Unexpected native launch or control interval')
                    for t,u in enumerate(cmds):
                        # A 30 fps real-time sample of every two 60 Hz controls. Use
                        # the terminal state in the last sample slot instead of an
                        # extra gameplay frame that would delay the next serve.
                        if t%2==0 and len(cmds)-t>2:
                            now=float(arena.data.time)
                            here=bisect_right(times,now+1.e-9)
                            canvas=frame(arena.render_broadcast(renderer),q,j,now,q['opening_count']+here,here)
                            encoder.stdin.write(canvas.tobytes());total_frames+=1
                        z=arena.exchange(np.asarray(u,dtype=float),T.MP.FAR_COMMAND)
                        if (z[2] or z[3])!=(t+1==len(cmds)) or z[3]:
                            raise ValueError('Native point stopped early, late, or was censored')
                    events=list(arena.events);placements=arena.point_placements()
                    if digest_json(events)!=digest_json(q['events']) or digest_json(placements)!=digest_json(q['placements']):
                        raise ValueError('The filmed physical events or placements differ from the signed archive')
                    score=audit.native_stats(events);grade=audit.update_count(q['opening_count'],score)
                    if score['near_score_times']!=times or grade['closing']!=q['closing_count'] or grade['reason']!=q['reason']:
                        raise ValueError('Independent referee record disagrees with HUD')
                    if any(r['target']!=list(T.C.plan.DRAW(q['card'],r['leg'])) for r in placements['requested']):
                        raise ValueError('Incorrect opponent request rendered')
                    now=float(arena.data.time)
                    canvas=frame(arena.render_broadcast(renderer),q,j,now,grade['closing'],score['near'],True)
                    encoder.stdin.write(canvas.tobytes());total_frames+=1
                    stats.append(dict(index=j,id=q['card']['id'],all_signed_controls=len(cmds),
                        frame_first=begin_frame,frame_last=total_frames-1,physical_seconds=now,
                        opening=q['opening_count'],legal_added=score['near'],closing=grade['closing'],reason=grade['reason'],
                        official_terminal=score['official_terminal'],actions_sha256=digest_json(cmds),
                        events_sha256=digest_json(events),placements_sha256=digest_json(placements),
                        exact_original_events_and_placements=True,referee_times=times))
                    if j==1:
                        for _ in range(END_HOLD):encoder.stdin.write(canvas.tobytes())
                        total_frames+=END_HOLD
                    print('TT527 film point',j+1,q['card']['id'],score['near'],grade['closing'],flush=True)
                encoder.stdin.close()
                if encoder.wait():raise RuntimeError('Encoding did not finish')
        v=codec(part);s=v['streams'][0]
        if s['codec_name']!='h264' or s['pix_fmt']!='yuv420p' or s['avg_frame_rate']!=f'{FPS}/1' or int(s['nb_frames'])!=total_frames:
            raise ValueError('Video output does not match the frame ledger')
        part.replace(MOVIE)
        _write(PROOF,dict(source_path=str(SOURCE),source_sha256=source_hash,plan_sha256=plan_hash,stream=STREAM,
            source_code_sha256=_hash(Path(__file__)),movie_path=str(MOVIE),movie_sha256=_hash(MOVIE),
            fps=FPS,all_frames=total_frames,final_still_frames=END_HOLD,point_boundary_hold_frames=0,
            physical_play_seconds=sum(r['physical_seconds'] for r in stats),
            presentation_s='Source play sampled at 30 fps from 60 Hz native controls; each endpoint occupies its last frame slot. Only the explicitly marked end frame is held, for 1.2 s after play.',
            stock_on_first_assigned_point=_read(study.ROOT/'streak-14-stock.json.gz')['points'][0]['closing_count'],
            no_near_policy_or_camera_input_constructed=True,original_opponent_and_assignments=True,
            launches=2,points=stats,codec=v,cpu_seconds=process_time()-cpu,wall_seconds=monotonic()-started))
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.kill();encoder.wait()
        part.unlink(missing_ok=True)

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--core',type=int)
    cli.add_argument('--preview',type=Path);a=cli.parse_args();render(a.core,a.preview)
