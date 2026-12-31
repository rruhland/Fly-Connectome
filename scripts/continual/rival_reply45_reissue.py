"""CL2045. Recompute issued joint rates from public inputs and observed forecasts."""
from copy import deepcopy
from pathlib import Path
from time import process_time
import sys

import numpy as np

from .rival_reply45_trial import branch, ROOT, checked, save, pins, output, schedule


class Observer(branch.Player):
    estimates = None

    def early(self, t):
        if self.estimates is None:
            return super().early(t)
        # The branch recorder saved the six public estimates. It did not save
        # raw overhead frames. No truth, contact, request or movement labels here.
        f = self.estimates.pop(t)
        return None if f is None else np.array(f)


def replay(who, record, change):
    actor = deepcopy(who, {id(v): v for v in (who.models, who.practice, who.optical,
                                              who.ordinary.player.acquired)})
    actor.pending = change
    actor.estimates = {r["t"]: r["guess"] for r in record["trials"]}
    actions = []
    for paid, packet, q, ref in record["obs"]:
        actions.append(actor.step(paid, packet, np.asarray(q), np.asarray(ref), None))
    np.testing.assert_array_equal(actions, np.asarray(record["action"])[:, :5])
    assert not actor.estimates and actor.pending is None
    cues = [r for r in actor.ordinary.requests if r["tick"] >= who.ordinary.phase]
    assert cues == record["cues"]
    return len(actions)


def verify(panel, n=24):
    from . import intercept_games as current
    files = {Path(__file__), Path(current.__file__)}
    actions = schedule(panel, files)
    models = branch.archive.load(files)
    counts = {role: 0 for role in actions}
    strokes = 0
    with current.context(), branch.NATIVE.guard.supported():
        ordinary = branch.original.job.earlier.player("original", [])
        for i in range(n):
            p = branch.source.ARCHIVE/f"{panel}-{i}.json.gz"
            data = branch.GAME.read(p)
            files.add(p)
            g = data["game"]
            assert data["before"] == branch.original.job.state(ordinary)
            recorded = checked(output(panel, i), files)
            lookup = {tuple(r["index"]): r for r in recorded["rows"]}
            who = Observer(ordinary, *models)
            who.begin((-1, 1)[i%2])
            offset = 0
            views = dict(g["samples"])
            for point in g["points"]:
                starts = branch.target_map(g, point, offset)
                who.point()
                for k, ((paid, packet, q, ref), u) in enumerate(zip(point["obs"], point["actions"], strict=True)):
                    if k in starts:
                        j, label = starts[k]
                        row = lookup.pop((i, point["point_index"], j))
                        assert row["branch"] == label
                        strokes += 1
                        for role, change in actions.items():
                            counts[role] += replay(who, row["results"][role], change)
                    answer = who.step(paid, packet, np.array(q), np.array(ref), views.pop(offset+k, None))
                    np.testing.assert_array_equal(answer, u[:5])
                offset += len(point["obs"])
            assert not views and not lookup
            assert data["after"] == branch.original.job.state(ordinary)
    return dict(approaches=strokes, commands=counts, pins=pins(files), cpu=process_time())


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    panel = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    proof = verify(panel, n)
    if n == 24:
        save(ROOT/f"reissue-{panel}.json", proof)
    print(proof["approaches"], proof["commands"], proof["cpu"])
