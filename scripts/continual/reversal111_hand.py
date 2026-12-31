"""Independent rendering of controls, including a faster supported withdrawal."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import reversal111_panel as app, rebound_practice107_hand as hand
from .reversal111_panel import ROOT,trial,play,source,screen,fast,delivery,H

OUT=ROOT/"hands.json.gz"
SCENES=(*hand.SCENES,"fast")
PLAN=ROOT/"HAND.md"


def replay(row,w,params,key):
    a=app.Skill(w,key).session(params)
    for j,r in enumerate(row["log"]):
        frames=tuple(trial.s.stream.Frame(**d) for d in r["frames"])
        obs=trial.s.stream.Observation(r["t"],None,tuple(r["q"]),tuple(r["ref"]),tuple(r["ref"]),
                     None,r["blade"],frames,False,False,True)
        result=hand.issue(obs,row["first"],a)
        if result:
            return result, a.vision.first
    return None,None


def play_scene(camera,p,k,cfg,w,params,h,scene):
    # Reuse the earlier two-camera renderer. The new policy can only see
    # stamped numeric observations accepted by the public clock.
    use=hand.images.Hand.scene
    if scene in ("dip","fast"):
        dip=hand.challenge(.135+h*.001)
        speed=1.5 if scene=="fast" else 1.
        def use(model,t,frame):
            return dip(model,t*speed,frame)
    with patch.object(hand.images.Hand,"scene",use),patch.object(hand,"panel",app):
        return [hand.test(x,k,camera(j),cfg,w,params,"dip" if scene=="fast" else scene)
                   for j,x in enumerate(p)]


def counts(rows):
    result={}
    for h in H:
        result[h]={}
        for name in SCENES:
            group=[r for r in rows if r["height"]==h and r["scene"]==name]
            assert [r["j"] for r in group]==list(range(8))
            result[h][name]={}
            for key in ("fixed","plain"):
                hits=[v for r in group if (v:=r[key][0])]
                result[h][name][key]=dict(n=len(hits),after=sum(v["late"] for v in hits))
    return result


def run():
    import cv2
    cv2.setNumThreads(1)
    t=process_time()
    files=app.fileset()|{PLAN,Path(__file__),Path(hand.__file__),Path(hand.images.__file__),
          Path(hand.inert.__file__),Path(hand.images.dc.__file__),Path(hand.images.cam.__file__),
          Path(hand.queue.__file__)}
    w=screen.load()[0]
    params=fast.base.app.weights()[1]
    rows=[]
    for h in H:
        p,k,_,cfg=source.source(0,h)
        _,camera,_=play.practice.prepare("mjpg-same",0)
        for scene in SCENES:
            group=play_scene(camera,p,k,cfg,w,params,h,scene)
            for j,r in enumerate(group):
                r.update(height=h,scene=scene,j=j)
                r["plain"]=replay(r,w,params,"plain")
                r["fixed"]=replay(r,w,params,"fixed")
                assert r["fixed"][0]==r["trigger"]
                if r["trigger"]:
                    assert r["plain"][0] and r["plain"][0]["time"]<=r["trigger"]["time"]
            rows.extend(group)
            print(h,scene,[sum(bool(r[key][0]) for r in group) for key in ("fixed","plain")],
                        round(process_time()-t,1),flush=True)
    delivery.store(OUT,dict(rows=rows,stats=counts(rows),pins=delivery.pins(files),cpu=process_time()-t))


if __name__=="__main__":
    run()
