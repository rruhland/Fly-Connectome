"""Film two complete paired direct-arm examples, synchronized to the common serve."""
from bisect import bisect_right
from contextlib import ExitStack, closing
from pathlib import Path
from subprocess import PIPE, Popen
from unittest.mock import patch

from PIL import Image, ImageDraw

from . import tt482_response_search as study
from . import tt462_streak_witness as native
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import mujoco
from .tt29_vision_replay import font
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt482_direct_film")
CASES=(7842,14754)
W,H=480,360


def render_pairs(records, cases, movie, titles, proof_path, source_hash):
    motor=native.motor
    ready=_read(motor.T.b.SOURCE)["ready"]
    movie.parent.mkdir(exist_ok=True)
    temp=movie.with_suffix(".tmp.mp4")
    encoder=Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{2*W}x{H+70}",
                   "-r","20","-i","-","-an","-c:v","libx264","-preset","veryfast","-threads","1",
                   "-pix_fmt","yuv420p","-movflags","+faststart",str(temp)],stdin=PIPE)
    fonts=font(16,True),font(13,False)
    proof=[]
    try:
        for ident in cases:
            pair=[next(r for r in records if r["role"]==role and r["id"]==ident) for role in ("base","trained")]
            if any(len(r["points"])!=1 for r in pair):
                raise ValueError("Expected one uninterrupted native point per side")
            with ExitStack() as ctx:
                ctx.enter_context(motor.C.speed.enabled())
                ctx.enter_context(motor.MP.centered(ready))
                ctx.enter_context(patch.object(motor.C.core,"draw",motor.draw))
                ctx.enter_context(study.c.rival.enabled([]))
                courts=[]
                for r in pair:
                    p=r["points"][0]
                    arena=ctx.enter_context(closing(motor.C.core.arena()))
                    arena.launch(p["shot"],card=p["card"])
                    arena.partner.reset(seed=p["card"]["seed"])
                    arena.model.vis.quality.offsamples=0
                    arena.model.vis.global_.offwidth=max(W,arena.model.vis.global_.offwidth)
                    arena.model.vis.global_.offheight=max(H,arena.model.vis.global_.offheight)
                    renderer=ctx.enter_context(closing(mujoco.Renderer(arena.model,height=H,width=W)))
                    game=p["game"]
                    courts.append((arena,renderer,game,native.native_stats(game["events"])["near_score_times"]))
                n=max(len(g["actions"]) for _,_,g,_ in courts)
                for t in range(n+1):
                    if t%3==0 or t==n:
                        frame=Image.new("RGB",(2*W,H+70),"#19242a")
                        pen=ImageDraw.Draw(frame)
                        pen.text((9,5),f"Same physical serve {ident}    ·    direct joint control",font=fonts[0],fill="white")
                        for j,(a,renderer,g,times) in enumerate(courts):
                            sec=float(a.data.time)
                            count=bisect_right(times,sec+1e-8)
                            title=titles[j]
                            status="Point ended" if t>=len(g["actions"]) else f"{sec:.1f} s"
                            pen.text((W*j+9,34),f"{title}     {count} legal returns",font=fonts[0],fill="#88ecca")
                            pen.text((W*(j+1)-12,36),status,font=fonts[1],anchor="rt",fill="white")
                            frame.paste(Image.fromarray(a.render_broadcast(renderer)),(W*j,70))
                        encoder.stdin.write(frame.tobytes())
                    for a,_,g,_ in courts:
                        if t<len(g["actions"]):a.exchange(g["actions"][t],motor.MP.FAR_COMMAND)
                for a,_,g,_ in courts:
                    if digest_json(a.events)!=digest_json(g["events"]) or digest_json(a.point_placements())!=digest_json(g["placements"]):
                        raise ValueError("Film replay disagreed with observed point")
                proof.append(dict(id=ident,scores=[r["value"] for r in pair]))
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError("Video encoding failed")
        temp.replace(movie)
        _write(proof_path,dict(source_sha256=source_hash,sha256=_hash(movie),pairs=proof,fps=20))
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        temp.unlink(missing_ok=True)


if __name__=="__main__":
    render_pairs(_read(study.HELD)["rows"],CASES,ROOT/"direct-arm-before-after.mp4",
                 ("Before practice","After practice"),ROOT/"proof.json",_hash(study.HELD))
