"""Film exact before/after executions of the same five-return training case, without a rally cap."""
from bisect import bisect_right
from contextlib import closing
import subprocess
from unittest.mock import patch

from PIL import Image,ImageDraw

from . import tt432_multireturn_feedback as course
from .tt19_view_full_game import digest_json
from .tt29_vision_replay import BROADCAST,font,start_renderer
from .tt4_transfer_trial import _read, _write, _hash

ROOT=course.ROOT/'uncapped'/'15386'
MOVIE=ROOT/'same-start-before-after.mp4'
WIDTH,HEIGHT=BROADCAST[0],BROADCAST[1]+69


def render():
    native=_read(ROOT/'results.json')
    summary={}
    path=MOVIE.with_name(MOVIE.stem+'.tmp.mp4')
    encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
        '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','2','-crf','20',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        for role,title in [('zero','Before practice'),('trained','Learned direct joint control')]:
            src=ROOT/f'held-{role}.json.gz';tape=_read(src);r=tape['rows'][0];card=tape['cards'][0]
            times=[s['landing'] for s in r['score']['shots'] if s['side']==1]
            with (course.C.speed.enabled(),course.MP.centered(tape['ready']),patch.object(course.C.core,'draw',course.C.central_draw),
                  closing(course.C.core.arena()) as a,closing(start_renderer(a)) as view):
                a.launch(r['shot'],card=card);a.partner.reset(seed=card['seed'])
                def frame():
                    sec=float(a.data.time);n=bisect_right(times,sec+1e-8)
                    im=Image.new('RGB',(WIDTH,HEIGHT),'#19242a')
                    im.paste(Image.fromarray(a.render_broadcast(view)),(0,69))
                    pen=ImageDraw.Draw(im)
                    pen.text((18,8),title,font=font(21,True),fill='#ffffff')
                    pen.text((18,37),'Same training start 15386   ·   Original simulation speed',font=font(15,False),fill='#d4e1dc')
                    pen.text((WIDTH-18,12),f'Arm returns  {n}',anchor='rt',font=font(20,True),fill='#84e7c4')
                    pen.text((WIDTH-18,40),f'{sec:.1f} s',anchor='rt',font=font(14,False),fill='#d4e1dc')
                    return im.tobytes()
                for i,u in enumerate(r['actions']):
                    if i%2==0:encoder.stdin.write(frame())
                    a.exchange(u,course.MP.FAR_COMMAND)
                ending=frame()
                for _ in range(18):encoder.stdin.write(ending)
                if (digest_json(a.events)!=native[role]['full_event_sha256'] or digest_json(a.point_placements())!=digest_json(r['placements'])
                        or a.launches!=1 or r['tt243']['stop']!='point'):
                    raise ValueError('Rendered competition diverged from native evidence')
                summary[role]=dict(source_sha256=_hash(src),controls=len(r['actions']),returns=r['score']['learner'],
                                   native_s=a.data.time,full_event_sha256=digest_json(a.events))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')
        path.replace(MOVIE)
        _write(ROOT/'movie.json',dict(fps=30,playback_speed=1,ending_freeze_frames=18,roles=summary,sha256=_hash(MOVIE)))
    finally:
        if encoder.poll() is None:
            encoder.kill();encoder.wait()
        path.unlink(missing_ok=True)


if __name__=='__main__':
    render()
