"""CL2038. Independent observation-order proof including censored intervals."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import rival_clock38_trial as trial, rally_rebuild_teacher as teacher, rally_rebuild_score as prior
from .rival_clock38_history import ROOT, LOCK, FINAL, arm, SOURCE, checked, games, pins, save


class Receiver:
    """One stream at a time. No native inputs or advance sight of the receipt."""
    def __init__(self, prior):
        self.memory = arm.Histories(prior)
        self.point()

    def point(self):
        self.latest = self.current = self.at = None
        self.clocks = {k: [] for k in arm.ROLES}

    def read(self, t, receipt, packet, trial=None):
        if packet is not None and packet[4] > .85:
            self.latest = packet
        if trial is not None:
            self.at = t
            self.current = arm.Interval(self.memory, trial["guess"])
            self.current.latest = self.latest
            for entries in self.clocks.values():
                entries.clear()
        if self.current is None:
            return
        self.current.observe(t-self.at, receipt, packet)
        for name, values in self.current.schedules().items():
            self.clocks[name][:] = values


def replay_stock(motion, movement, request, obs, actions, t, count):
    """Reissue the full stock approach, including reads beyond a local miss."""
    models = motion["models"]
    f = np.asarray(request["choice"]["f"])
    ordinary = prior.replay(motion["bank"], f, request["revision"], movement.home, motion["limits"])
    drive = trial.Drive(models, movement, obs[t][2][:5], obs[t-1][2][:5], f, ordinary, obs[t:t+9])
    control = np.array([drive(k, np.asarray(obs[t+k][2][:5]), np.asarray(obs[t+k][3][:5]))
                        for k in range(count)])
    np.testing.assert_allclose(control, np.asarray(actions[t:t+count])[:, :5], rtol=0., atol=1.e-8)


def verify(gameset, receiver, panel, records=None, motion=None):
    matched = closed = opened = paid = compared = uncued = stock = 0
    for i, game in enumerate(gameset):
        receiver.memory.begin((panel, i))
        starts = {s["t"]: s for s in game["trials"]}
        requests = {r["tick"]: r for r in game["requests"]}
        offset = 0
        for p in game["points"]:
            receiver.point()
            ready = p["obs"][0][3]
            turns = {}
            read = 0
            for tick, obs in enumerate(p["obs"]):
                now = tick+offset
                label = starts.pop(now, None)
                if label:
                    opened += 1
                    read = 0
                receipt, packet = obs[:2]
                receiver.read(now, receipt, packet, label)
                if receiver.current is not None and receiver.current.first == now-receiver.at:
                    if records is not None:
                        saved = records[closed]
                        assert saved["index"][:2] == [i, p["point_index"]]
                        assert saved["first"] == receiver.current.first
                        assert all([list(x) for x in receiver.clocks[k]] == saved["schedule"][k]
                                   for k in arm.ROLES)
                    closed += 1
                if label and motion is not None and not label["high"] and label["side"]:
                    params = (motion["models"][0][0], ready, obs[3], p["actions"][tick-1],
                              motion["limits"], label["guess"], "settle")
                    zero = trial.Preparation(*params)
                    if not zero.idle:
                        turns = dict(stock=zero)
                        issued = {name: [] for name in ("stock", *arm.ROLES)}
                        for role in arm.ROLES:
                            turns[role] = trial.Preparation(*params)
                            turns[role].schedule(role, receiver.clocks[role], motion["direction"])
                if turns and now in requests:
                    match = motion["rows"][matched]
                    assert match["index"][:2] == [i, p["point_index"]]
                    matched += 1
                    assert read == len(match["results"]["stock"]["pre"])
                    for role, tape in issued.items():
                        result = match["results"][match["mapping"][role]]
                        expected = result.get("pre")
                        if expected:
                            np.testing.assert_array_equal(tape, expected)
                            compared += len(tape)
                    replay_stock(motion, turns["stock"], requests[now], p["obs"], p["actions"],
                                 tick, match["issued"]-read)
                    stock += match["issued"]
                    turns.clear()
                for role, movement in turns.items():
                    issued[role].append(movement.prepare(receipt, packet))
                read += 1
            # A point may end after a paid stroke without another inward sight.
            if receiver.current is not None and receiver.current.first is None:
                paid += int(len(receiver.current.records) == 2)
                uncued += 1
            offset += len(p["obs"])
        assert not starts
    assert opened == closed+uncued
    if records is not None:
        assert closed == len(records)
    if motion is not None:
        assert matched == len(motion["rows"])
    return dict(intervals=opened, censored=uncued, censored_paid=paid, closed=closed,
                approaches=matched, reissued=compared, stock=stock)


def prove(end):
    files = {Path(__file__), Path(teacher.__file__), teacher.CUTS, Path(arm.__file__),
             Path(trial.__file__), Path(games.__code__.co_filename), Path(checked.__code__.co_filename)}
    if end == "carry":
        checked(FINAL, files)
    learner = Receiver([arm.Clock(), arm.Clock(True)])
    history = verify(games(SOURCE["joint"], "joint", files), learner, "joint")
    receiver = Receiver(learner.memory.models["carry"])
    results = dict(joint=history)
    limits = np.asarray(teacher.read(teacher.CUTS)["limits"])
    models = bank = None
    for panel in ("earlier", "next", "carry"):
        saved = checked(ROOT/f"history-{panel}.json", files)
        path = ROOT/f"{panel}.json.gz"
        motion = None
        if path.exists():
            rows = checked(path, files)["rows"]
            change = np.array(checked(LOCK, files)["direction"])
            if models is None:
                models = trial.load(files)
                bank = (*trial.patch.base.bank(), None)
                files.update([Path(prior.__file__), Path(prior.ordinary.__file__)])
            motion = dict(rows=rows, limits=limits, direction=change, models=models, bank=bank)
        results[panel] = verify(games(SOURCE[panel], panel, files),
                                receiver, panel, saved["rows"], motion)
        if panel == end:
            break
    return dict(results=results, pins=pins(files), cpu=process_time())


if __name__ == "__main__":
    end = sys.argv[1]
    assert end in ("earlier", "next", "carry")
    result = prove(end)
    save(ROOT/f"reissue-{end}.json", result)
    print(result["results"])
