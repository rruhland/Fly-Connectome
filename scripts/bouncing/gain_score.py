"""Compare within-flight pitch correction under matched offline desk conditions."""
from scripts.continual.bounce_gain import Gain
from scripts.continual.bounce_ascent import Ascent, Recent, upswing
from scripts.continual.bounce_rim import rim_face
from .donor_score import Comparison as Current
from .label_score import run_cli
from .sluggish_score import wrist_drives


class SingleCue(Ascent):
    def observed(self,now):
        if self.rule=="always":
            return True
        wrist = self.rule=="wrist"
        times = self.times if wrist else self.follow.samples
        return upswing(self.marks,times,now,self.start_time,wrist)


class Comparison(Current):
    def __init__(self,study):
        super().__init__("split")
        self.study = study
        self.roles = dict(prior="pan",relative="pan")
        if study in ("pilot","opening","wrist"):
            self.roles.update(replace="pan",vertical="pan",full="pan",soft="pan")
        if study in ("cue","pair"):
            self.roles.update(wrist="pan",table="pan",always="pan")
        if study in ("check","arm","verify"):
            self.roles.update(frozen="pan_frozen",cold="pan_cold",fresh="pan",reset="reset",
                              broken="pan",hold="hold")
        if study in ("test","weak","turn","physics","changed","grip"):
            self.roles.update(frozen="pan_frozen",fresh="pan")
        if study in ("physics","grip"):
            self.variant = "physics"
        if study=="changed":
            self.study = "turn"
        if study in ("trail","short","mixed"):
            self.roles.update(latest="pan")
        self.recent = study in ("changed","grip","verify")
        self.faces = dict.fromkeys(self.roles,rim_face)

    def profiles(self,profiles):
        if self.study in ("wrist","cue","arm","weak","trail","short"):
            return wrist_drives({b.fps for b in profiles.values()})
        return profiles

    def history(self,memory,weights):
        if self.study=="opening":
            self.previous.clear()
            weights.update(dict.fromkeys(self.roles,0.))
            memory.update(dict.fromkeys(memory))

    def vary_world(self,camera,k):
        if self.study!="short":
            return super().vary_world(camera,k)
        import numpy as np
        original = camera.capture
        rng = np.random.default_rng(int(camera.times[1]*1.e9)+410)
        def lower(t,world):
            camera.capture = original
            world.bounce = rng.uniform(.45,.60)
            original(t,world)
        camera.capture = lower

    def configure(self,t,k):
        super().configure(t,k)
        if t.window is not None and k!="prior":
            if self.recent:
                t.pitch_projection = None
                t.use_unload(rebound=True,reuse=True,ascent=True)
                return
            if self.study not in ("pilot","opening","wrist"):
                if self.study in ("trail","short","mixed") and k=="relative":
                    t.pitch_projection = Recent(t.window,t.follow,t.center,lambda:t.session.last,
                                                t.marks,t.frames.wrist_times)
                elif k in ("table","wrist","always"):
                    cue = SingleCue(t.window,t.follow,t.center,lambda:t.session.last,
                                    t.marks,t.frames.wrist_times)
                    cue.rule = k
                    t.pitch_projection = cue
                else:
                    t.pitch_projection = Ascent(t.window,t.follow,t.center,lambda:t.session.last,
                                                t.marks,t.frames.wrist_times)
                return
            rule = "raised" if k=="relative" else k
            t.pitch_projection = Gain(t.window,t.follow,t.center,lambda:t.session.last,rule)

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["extra"] = getattr(t.pitch_projection,"extra",[])
        r["gain"] = getattr(t.pitch_projection,"changed",[])


if __name__=="__main__":
    run_cli(__doc__,("pilot","opening","wrist","cue","pair","check","arm","test","weak",
                     "turn","physics","trail","short","mixed","verify","changed","grip"),Comparison)
