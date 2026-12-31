"""CL2117. Check the live extension on the existing CL2100 public observation streams."""
from pathlib import Path
import sys
import numpy as np

from . import low_return117 as live

ROOT = Path("artifacts/cl2117_low_return")


def run():
    from . import rival_stride63 as stride, rival_clock38_trial as library
    from . import rally_continuation95 as old, intercept_games as public
    from . import rally_shift82_trial as store

    class Record(old.Controller):
        def step(self, *args):
            self.normal = super().step(*args)
            return self.normal

    class Audit(live.extend(Record)):
        def point(self):
            super().point()
            self.point_index += 1
            self.shot = -1

        def step(self, *args):
            before = len(self.ordinary.requests)
            u = super().step(*args)
            if len(self.ordinary.requests) > before:
                self.shot += 1
            self.count += 1
            actor = self.active_low
            if actor is not None:
                k = len(actor.reader.stroke.frames)-1
                if k == live.K and not self.proposed:
                    self.proposed = True
                    self.events.append(dict(index=[self.point_index, self.shot], use=actor.use,
                                            command=np.array(u[:5]), height=actor.height))
                if k < live.K or not actor.use:
                    np.testing.assert_array_equal(u, self.normal)
            else:
                self.proposed = False
                np.testing.assert_array_equal(u, self.normal)
            # Preserve the archived player's chronology, including prior writes,
            # and compare actual diverging movements separately in native cuts.
            self.previous = np.array(self.normal[:5])
            return self.normal

    modules = (live, old, old.source, old.high, stride, stride.live, stride.job, library, public,
               stride.job.game, stride.job.guard, stride.job.earlier, store, store.history)
    files = {Path(__file__), ROOT/"SUPPORT.md", *old.update.sources(), *(Path(m.__file__) for m in modules)}
    skill = live.wide.load(files)
    prior, _ = stride.sample.trained(files)
    arms = library.load(files)
    opening = stride.opening.load(files)
    balance = old.high.load(files)
    results = []
    with public.context(), stride.job.guard.supported():
        for role in ("carry", "frozen"):
            a = stride.job.player("original" if role == "carry" else "frozen", [])
            a.flight = stride.live.Track(prior, role == "carry")
            a.retarget = old.update.Memory(writes=role == "carry")
            for i in range(24):
                path = ROOT.parent/"cl2100_rally_random"/f"{role}-{i}.json.gz"
                files.add(path)
                saved = store.history.read(path)
                who = Audit(a, *arms, opening=opening, balance=balance, response="hold", wide_skill=skill)
                who.begin((-1, 1)[i%2])
                who.events, who.count, who.point_index, who.proposed = [], 0, -1, False
                stride.job.game.issue(who, saved["game"])
                result = dict(stride.job.state(a), transit=a.flight.signature(),
                              ordinary_rising=a.retarget.signature())
                assert result == saved["after"]
                results.append(dict(index=["cl2100-"+role, i], count=who.count, proposals=who.events))
                print(role, i, who.count, len(who.events), round(store.history.cpu(), 2), flush=True)
    store.save(ROOT/"adapter.json", files, games=results)


if __name__ == "__main__":
    sys.setrecursionlimit(8500)
    run()
