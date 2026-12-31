"""CL2070. Active simulation adapter. The public observer consumes marks only."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import passive_turn70 as optical, sight_play46 as old
from .sight_play46 import N, M, archive, live, setup

ROOT = Path("artifacts/cl2070_passive_turn")
LOCK = ROOT/"inputs.sha256"
ROLES = ("turn", "frozen", "delay")
MODES = dict(turn="turn", frozen="turn", delay="delay")


def inputs():
    paths = {ROOT/"PROTOCOL.md", old.LOCK}
    paths.update(Path(m.__file__).resolve().relative_to(Path.cwd()) for m in (old, optical))
    paths.add(Path(__file__).resolve().relative_to(Path.cwd()))
    for parent in (old.ROOT, old.optics.ROOT):
        source = parent/"files.sha256"
        paths.add(source)
        for line in source.read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            if name.startswith("tests/"):
                continue
            p = Path(name)
            assert sha256(p.read_bytes()).hexdigest() == expected
            paths.add(p)
    assert old.inputs() == old.LOCK.read_text()
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(paths))


class Read:
    """Change only the engage bit. Keep the underlying CL1955 track identical."""
    def __init__(self, mode):
        if mode not in MODES.values():
            raise ValueError("Unknown trial")
        self.mode = mode
        self.eye = optical.Observer()
        self.delay = optical.Delay()

    def read(self, obs, paired):
        current, turn = self.eye.read(obs.time, obs.blade, obs.frames)
        assert replace(current, engage=paired.engage) == paired
        delayed = self.delay.read(current, paired.engage)
        return replace(current, engage=turn is not None if self.mode == "turn" else delayed)


class Active(old.Compare):
    """Keep CL2046 exposure hashes and unused reference descriptors for audit."""
    def __init__(self, mode):
        super().__init__("paired")
        self.public = Read(mode)

    def observe(self, obs):
        return self.public.read(obs, super().observe(obs))


def room(i):
    start = process_time()
    response, kind, drops, law = setup.body(i)
    actors = {k:live.prior.player("curve") for k in ROLES}
    histories = {k:[] for k in ROLES}
    rows = []
    for j,p in enumerate(drops):
        reuse = {}
        for k,actor in actors.items():
            mode = MODES[k]
            key = mode, actor.estimate().values().tobytes(), actor.weights().tobytes()
            if key not in reuse:
                reuse[key] = len(rows)
                with patch.object(old, "Compare", Active):
                    rows.append(old.trial(p, law, i, j, actor, mode))
            index = reuse[key]
            before = actor.save()
            if k != "frozen":
                actors[k] = live.prior.advance(actor, {"reading":rows[index]["reading"]})
            histories[k].append(dict(row=index, before=before, after=actors[k].save()))
        if j == 0:
            assert histories["turn"][0]["row"] == histories["frozen"][0]["row"]
    return dict(i=i, response=response, kind=kind, rows=rows, histories=histories,
                cpu=process_time()-start, inputs=sha256(LOCK.read_bytes()).hexdigest())


def main():
    import cv2
    cv2.setNumThreads(1)
    current = inputs()
    if LOCK.exists():
        assert LOCK.read_text() == current
    else:
        with LOCK.open("x") as stream:
            stream.write(current)
    for i in range(N):
        dest = ROOT/f"room-{i}.json.gz"
        if dest.exists():
            data = archive.load(dest)
            assert data["inputs"] == sha256(LOCK.read_bytes()).hexdigest() and data["i"] == i
        else:
            data = room(i)
            archive.save(dest, data)
        print(i, len(data["rows"]), round(data["cpu"], 3), flush=True)


if __name__ == "__main__":
    main()
