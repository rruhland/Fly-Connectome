"""Film two command-only TT211 points on one original simulation clock."""
import argparse
from bisect import bisect_right
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt29_vision_replay import font, start_renderer
from .tt31_ready import centered
from .tt37_opponent import arena, draw

ROOT=Path("artifacts/tt211_open_short_scaffold")
MOVIE=ROOT/"watch-12644-frozen-vs-active.mp4"
FPS=30
WIDTH,HEIGHT=1280,668
PANEL,VIEW_H=604,453
HOLD=30
NAMES=("frozen","active")
HEADINGS=("Frozen memory","Active learning")
COLORS=("#b5c9e7","#79e3b6")
MUTED="#a0adc0"
TEXT="#f3f5fa"


def checked():
    docs=[]
    tapes={}
    manifest=_read(ROOT/"native-verification.json")["proofs"]
    for name,own in zip(NAMES,(6,11),strict=True):
        path=ROOT/f"fast-01-{name}-cad.json"
        proof=_read(path)
        tape=ROOT/proof["tape"]
        source=_read(tape)
        r=source["rows"][0]
        if (len(source["rows"])!=1 or _hash(path)!=manifest[path.name] or _hash(tape)!=proof["tape_sha256"]
            or digest_json(r["events"])!=proof["event_sha256"] or r["score"]["learner"]!=own
            or proof["own"]!=own or proof["clearance"]["penetration_samples"]!=0 or proof["launches"]!=1
            or proof["issued_controls"]!=len(r["actions"]) or source["opening_side"]!=1):
            raise ValueError("Need the two independently verified native tapes")
        docs.append((source,r,proof))
        tapes[name]=dict(file=tape.name,sha256=_hash(tape),native_receipt=path.name,native_sha256=_hash(path))
    (a,x,_),(b,y,_)=docs
    if a["ready"]!=b["ready"] or a["cards"]!=b["cards"] or x["shot"]!=y["shot"] or x["shot"]["id"]!=12644:
        raise ValueError("The two points do not share starting pose, release and opponent draw stream")
    if x["memory"]["before"]!=y["memory"]["before"] or x["memory"]["before"]!=x["memory"]["after"]:
        raise ValueError("The frozen arm did not use the same initial motor bank")
    tick=next(i for i,(u,v) in enumerate(zip(x["actions"],y["actions"])) if u!=v)
    seconds=tick/60
    prefixes=[[e for e in r["events"] if e["time"]<=seconds+1.e-7] for r in (x,y)]
    if tick!=436 or prefixes[0]!=prefixes[1] or audit(prefixes[0],opening_side=1)["learner"]!=4:
        raise ValueError("Different archived divergence or common physical prefix")
    return docs,tapes,tick


def encoder(path):
    return subprocess.Popen([
        "ffmpeg","-y","-loglevel","error","-f","rawvideo","-pixel_format","rgb24",
        "-s",f"{WIDTH}x{HEIGHT}","-r",str(FPS),"-i","-","-an","-c:v","libx264",
        "-preset","medium","-threads","1","-filter_threads","1","-crf","21",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(path),
    ],stdin=subprocess.PIPE)


def close_renderer(target):
    if target._gl_context is not None:
        target._gl_context.make_current()
    target.close()


class Lane:
    def __init__(self, doc, row, proof, stack):
        self.card=doc["cards"][0]
        self.row=row
        self.proof=proof
        # film() installs the shared original body before constructing either plant.
        self.arena=arena([self.card],protocol="random")
        stack.callback(self.arena.close)
        self.arena.launch(row["shot"],card=self.card)
        self.arena.partner.reset(seed=self.card["seed"])
        self.renderer=start_renderer(self.arena)
        stack.callback(close_renderer,self.renderer)
        self.length=len(row["actions"])
        self.index=0
        self.far=np.zeros(5)
        self.landings=[s["landing"] for s in audit(row["events"],opening_side=1)["shots"] if s["side"]==1]
        self.cached=None

    @property
    def done(self):
        return self.index==self.length

    def next(self):
        if self.done:
            return
        _,_,done,capped,_=self.arena.exchange(self.row["actions"][self.index],self.far)
        self.index+=1
        if done or capped:
            if not self.done:
                raise ValueError("A playback ended before the last verified issued control")
        if self.done and not (done or capped):
            raise ValueError("Verified terminal control did not end the point")

    def image(self):
        if self.cached is None or not self.done:
            if self.renderer._gl_context is not None:
                self.renderer._gl_context.make_current()
            picture=self.arena.render_broadcast(self.renderer)
            result=Image.fromarray(picture).resize((PANEL,VIEW_H),Image.Resampling.LANCZOS)
            if self.done:
                self.cached=result
            return result
        return self.cached

    def count(self):
        return bisect_right(self.landings,float(self.arena.data.time)+1.e-8)

    def verify(self):
        measured=float(self.arena.data.time)
        r=self.row
        if (self.index!=self.length or self.count()!=r["score"]["learner"] or self.arena.launches!=1
            or abs(measured-self.proof["simulation_s"])>1.e-8
            or digest_json(self.arena.events)!=self.proof["event_sha256"]
            or digest_json(self.arena.point_placements())!=digest_json(r["placements"])
            or digest_json(audit(self.arena.events,opening_side=1))!=digest_json(r["score"])):
            raise ValueError("The rendered command replay differs from the audited original")
        for i,request in enumerate(self.arena.point_placements()["requested"]):
            expected,kind=draw(self.card,i,"random",None)
            if request["target"]!=list(expected) or request["draw"]!=kind:
                raise ValueError("The rendering branch changed a TT37 draw")
        return dict(controls=self.length,own=r["score"]["learner"],opponent=r["score"]["opponent"],
                    survival_s=measured,event_sha256=self.proof["event_sha256"],exact_events=True,
                    exact_placements=True,launches=self.arena.launches,terminal_reason=self.proof["terminal_reason"],
                    prior_cad_samples=self.proof["clearance"]["samples"])


def panel(canvas,x,lane,name,color):
    D=ImageDraw.Draw(canvas)
    y=87
    D.rounded_rectangle((x,y,x+PANEL-1,y+518),radius=12,fill="#182230",outline="#344358",width=1)
    D.rounded_rectangle((x+13,y+11,x+18,y+42),radius=2,fill=color)
    D.text((x+29,y+7),name,font=font(23,True),fill=TEXT)
    D.text((x+29,y+36),"Reward writes off" if name==HEADINGS[0] else "Earned motor updates enabled",
           font=font(14,False),fill=MUTED)
    D.text((x+PANEL-57,y+1),str(lane.count()).zfill(2),font=font(35,True),fill=color,anchor="mt")
    D.text((x+PANEL-57,y+40),"ARM RETURNS",font=font(10,True),fill=MUTED,anchor="mt")
    canvas.paste(lane.image(),(x,y+58))
    D.rectangle((x,y+57,x+PANEL-1,y+57),fill="#344358")
    if lane.done:
        D.rounded_rectangle((x+14,y+71,x+221,y+101),radius=6,fill="#19222d",outline="#e4b66e",width=1)
        D.text((x+24,y+78),f"POINT FINISHED · {float(lane.arena.data.time):.2f} s",font=font(13,True),fill="#ffe2ab")


def compose(lanes,seconds,tick,divergence):
    frame=Image.new("RGB",(WIDTH,HEIGHT),"#101823")
    D=ImageDraw.Draw(frame)
    D.text((24,12),"Can learning change one rally?",font=font(29,True),fill=TEXT)
    D.text((25,48),"SO-101 at the near end · identical starting bank and randomized opponent stream",
           font=font(15,False),fill=MUTED)
    D.rounded_rectangle((1030,13,1256,66),radius=9,fill="#182230",outline="#344358")
    D.text((1045,22),f"{seconds:05.2f} s",font=font(24,True),fill=TEXT)
    D.text((1240,26),"SIM TIME · 1×",font=font(13,True),fill=MUTED,anchor="rt")
    for x,l,title,color in zip((24,652),lanes,HEADINGS,COLORS,strict=True):
        panel(frame,x,l,title,color)
    marker=tick>=divergence
    highlight=marker and tick-divergence<60
    fill="#584020" if highlight else "#223045"
    border="#e6b362" if highlight else "#3c5069"
    D.rounded_rectangle((24,619,1255,651),radius=8,fill=fill,outline=border)
    message=("Commands begin to differ at 7.27 s, after four arm returns each" if marker
             else "Identical commands so far · measured release 12644")
    D.text((640,626),message,font=font(15,True),anchor="mt",fill="#fff0d0" if highlight else TEXT)
    return frame


def film(path):
    docs,tapes,divergence=checked()
    temp=path.with_name("."+path.stem+"-working.mp4")
    clock_policy="Synchronized from the same initial native state at 60 Hz. Sample both at 30 Hz. Hold terminal states without advancing either finished simulation."
    out=encoder(temp)
    try:
        with ExitStack() as stack:
            with centered(docs[0][0]["ready"]):
                lanes=[Lane(*doc,stack) for doc in docs]
                if any(abs(l.arena.control_dt-1/60)>1.e-9 for l in lanes):
                    raise ValueError("Changed control timestamp")
                n=math.ceil(max(l.length for l in lanes)/2)+1
                frame=None
                signatures=[]
                common_checked=0
                for k in range(n):
                    tick=2*k
                    for step in range(max(0,tick-2),tick) if k else ():
                        for lane in lanes:
                            lane.next()
                        if step+1<=divergence:
                            a,b=(w.arena.data for w in lanes)
                            if not np.array_equal(a.qpos,b.qpos) or not np.array_equal(a.qvel,b.qvel):
                                raise ValueError("The replay states disagree before the first changed command")
                            common_checked+=1
                    shown=min(tick/60,max(float(l.arena.data.time) for l in lanes))
                    frame=compose(lanes,shown,tick,divergence)
                    out.stdin.write(frame.tobytes())
                    signatures.append(dict(frame=k,sim_s=shown,own=[l.count() for l in lanes],finished=[l.done for l in lanes]))
                if common_checked!=divergence:
                    raise ValueError("The renderer did not verify the full shared control prefix")
                # Only the end state is held after native time has ended.
                for _ in range(HOLD):
                    out.stdin.write(frame.tobytes())
                verification={name:l.verify() for name,l in zip(NAMES,lanes,strict=True)}
    finally:
        out.stdin.close()
        code=out.wait()
    if code:
        raise RuntimeError(f"Video encoder returned {code}")
    metadata=json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration","-of","json",str(temp),
    ],text=True))
    s,=metadata["streams"]
    duration=float(metadata["format"]["duration"])
    if (s["codec_name"]!="h264" or (s["width"],s["height"],s["r_frame_rate"])!=(WIDTH,HEIGHT,"30/1")
        or int(s["nb_frames"])!=n+HOLD or abs(duration-(n+HOLD)/FPS)>.002):
        raise ValueError("The locally playable video does not match the native clock plus declared end hold")
    temp.replace(path)
    checkpoints=[signatures[0],signatures[divergence//2],signatures[-1]]
    left_end=next(s for s in signatures if s["finished"]==[True,False])
    _write(path.with_suffix(".json"),dict(schema="tt211-frozen-vs-active-native-movie-1",movie=path.name,
        video_sha256=_hash(path),sources=tapes,left="frozen",right="active",release=12644,
        prior_same_bank=docs[0][1]["memory"]["before"],divergence_tick=divergence,divergence_s=divergence/60,
        diverge_after_own=4,exact_shared_control_states=common_checked,speed=1.0,fps=FPS,live_frames=n,
        end_hold_frames=HOLD,total_frames=n+HOLD,duration_s=duration,clock_policy=clock_policy,
        render_checkpoints=checkpoints,left_finished_frame=left_end,verification=verification,
        training_points_executed=0,encoded=metadata))
    print(path,n+HOLD,duration,verification,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=MOVIE)
    a=p.parse_args()
    film(a.output)
