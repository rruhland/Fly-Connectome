"""CL2068. Restore changed high cues and let both visual loops respond through the next shot."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import rival_reply45_fork as branch, rival_rise68 as actor
from . import rival_rise68_transfer as transfer, rival_rise68_score as score
from .rival_rise68_trial import ROOT, pins, SOURCE
from . import rival_fresh as edge, rival_stride63 as stride

PANELS = ("earlier", "next", "carry", "stride")
ORIGINAL_MAP = branch.target_map


def intervention(panel, files, stack):
    """Limit the alteration to the target stroke. Use the prior policy on its successor."""
    jobs = branch.original.job
    base = branch.original.player.Controller
    options = {}
    if panel in ("carry", "stride"):
        options["opening"] = edge.opening.load(files)
        base = edge.Controller if panel == "carry" else stride.Controller
    if panel == "stride":
        prior, _ = stride.sample.trained(files)
        create, original_state = jobs.earlier.player, jobs.state

        def player(role, experience):
            a = create(role, experience)
            a.flight = stride.live.Track(prior, True)
            return a

        def state(a):
            return dict(original_state(a), transit=a.flight.signature())

        stack.enter_context(patch.object(jobs.earlier, "player", player))
        stack.enter_context(patch.object(jobs, "state", state))

    class Once(actor.extend(base)):
        pending = None

        def __init__(self, ordinary, *models):
            super().__init__(ordinary, *models, **options)

        def cue(self, t, ref, f):
            if self.pending:
                super().cue(t, ref, f)
                assert self.rising is not None
                self.pending = None
            else:
                base.cue(self, t, ref, f)
                self.rising = None

    return Once


class Record:
    def __init__(self, panel):
        path = "transfer" if panel == "stride" else "trials"
        data = score.read(path+".json.gz")
        assert pins(data["pins"]) == data["pins"]
        self.rows = []
        self.target = {tuple(r["index"]): r for r in data["panels"][panel]["rows"]
                       if not score.preserved(r)}

    def finished(self, game):
        self.game = game
        return not any(i == game for i, p, j in self.target)

    def select(self, game, point, offset):
        return {t: (j, label) for t, (j, label) in ORIGINAL_MAP(game, point, offset).items()
                if (self.game, point["point_index"], j) in self.target}

    def __call__(self, game, rows, files):
        for row in rows:
            source = self.target.pop(tuple(row["index"]))
            a, b = (row["results"][name] for name in ("stock", "confirm"))
            n = min(len(a["action"]), len(b["action"]), source["n"])
            first = next(i for i in range(n) if a["action"][i] != b["action"][i])
            assert a["obs"][:first+1] == b["obs"][:first+1]
            assert a["first"]["near_landed"] == score.output(source, "stock")["grades"][0]["win"]
            row["changed_at"] = first
            self.rows.append(row)


def run(panel):
    if panel not in PANELS:
        raise ValueError(panel)
    dest = ROOT/f"live-{panel}.json.gz"
    assert not dest.exists()
    start = process_time()
    files = {Path(__file__), *transfer.verify(), ROOT/"transfer.json.gz"}
    files.update(Path(m.__file__) for m in (transfer, branch, stride, stride.live, stride.retreat,
                 stride.sample, edge, edge.opening, actor))
    store = Record(panel)
    with ExitStack() as stack:
        who = intervention(panel, files, stack)
        folder = stride.ROOT if panel == "stride" else SOURCE[panel]
        stack.enter_context(patch.multiple(branch, Player=who, target_map=store.select))
        stack.enter_context(patch.object(branch.source, "ARCHIVE", folder))
        branch.frame("carry" if panel == "stride" else panel, {"stock": None, "confirm": True},
                     store, files)
    assert not store.target
    payload = dict(panel=panel, rows=store.rows, cpu=process_time()-start, pins=pins(files))
    with dest.open("xb") as fp:
        fp.write(gzip.compress(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print("verified", panel, len(store.rows), payload["cpu"], flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(8200)
    for key in sys.argv[1:]:
        run(key)
