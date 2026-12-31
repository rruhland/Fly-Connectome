"""Shadow the inherited public player and compare the first proposed new command."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import match_skill126_live as actor
from .match_skill126_cases import ROOT,live,write,read
from .match_skill126_lock import LOCK

OUT = ROOT/"adapter.json"


def run():
    from . import rival_stride63 as stride, rival_clock38_trial as library
    from . import rally_continuation95 as old, intercept_games as public
    from . import rally_shift82_trial as history

    modules = (old,old.source,old.high,stride,stride.live,stride.job,library,public,stride.job.game,
               stride.job.guard,stride.job.earlier,history,history.history)
    files = {Path(__file__), *old.update.sources(), *(Path(m.__file__) for m in modules)}
    read(LOCK,files)
    skill = actor.load(files)
    wide = live.load(files)
    prior,_ = stride.sample.trained(files)
    arms = library.load(files)
    opening = stride.opening.load(files)
    balance = old.high.load(files)

    class Record(old.Controller):
        def step(self,*args):
            self.normal = super().step(*args)
            return self.normal

    class Shadow(actor.extend(Record,skill)):
        def point(self):
            super().point()
            self.pi += 1
            self.j = -1

        def step(self,*args):
            n = len(self.ordinary.requests)
            u = super().step(*args)
            self.count += 1
            if len(self.ordinary.requests)>n:
                self.j += 1
            early = self.advance
            pulse = self.revision126
            if early is not None and early.used==early.i-1:
                self.events.append(dict(index=[self.pi,self.j+1],mode="rear",command=u))
            if pulse is not None and len(pulse.stroke.frames)==5 and pulse.use:
                self.events.append(dict(index=[self.pi,self.j],mode="timed",command=u))
            if not (self.upper126 or (early and early.used is not None) or (pulse and pulse.use)):
                np.testing.assert_array_equal(u,self.normal)
            self.previous = np.array(self.normal[:5])
            return self.normal

    games = []
    with public.context(),stride.job.guard.supported():
        for role in ("carry","frozen"):
            a = stride.job.player("original" if role=="carry" else "frozen",[])
            a.flight = stride.live.Track(prior,role=="carry")
            a.retarget = old.update.Memory(writes=role=="carry")
            for i in range(24):
                path = ROOT.parent/"cl2100_rally_random"/f"{role}-{i}.json.gz"
                files.add(path)
                saved = history.history.read(path)
                who = Shadow(a,*arms,opening=opening,balance=balance,response="hold",wide_skill=wide)
                who.begin((-1,1)[i%2])
                who.events,who.count,who.pi = [],0,-1
                stride.job.game.issue(who,saved["game"])
                result = dict(stride.job.state(a),transit=a.flight.signature(),
                              ordinary_rising=a.retarget.signature())
                assert result==saved["after"]
                games.append(dict(role=role,i=i,writes=who.count,events=who.events))
                if not (i+1)%6:
                    print(role,i+1,sum(len(g["events"]) for g in games),round(process_time(),1),flush=True)
    write(OUT,files,games=games,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(9000)
    run()
