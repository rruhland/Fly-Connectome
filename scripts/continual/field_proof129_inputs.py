"""Verification helper for the pre-existing local and upstream dependencies."""
from hashlib import sha256
from pathlib import Path
import sys

from . import field_proof129_play as play


def files():
    sim=play.sim
    result=set(sim.physics.rig.sources())|set(play.pilot.source.play.sample.sources())
    result.update(map(Path,play.base.pins()["local"]))
    result.update(play.base.ROOT/f"mjpg-{i}.json.gz" for i in range(2))
    base=Path(__file__).parent
    for name in ("ready_clock92_score","ready_edge","ready_edge_memory","ready_transfer85_queue",
                 "desk_marks","desk_cameras","desk_lessons60_panel","field_session","field_vision",
                 "release_optics","field_rates","ready_kit_motor","edge_return_session",
                 "isolation119","isolation119_contrast","isolation119_scenes","isolation119_window",
                 "reversal111","pitch_field"):
        result.add(base/(name+".py"))
    root=Path.cwd().resolve()
    return sorted({p.resolve().relative_to(root) for p in result})


def main():
    paths=files()
    target=play.ROOT/"inputs.sha256"
    output="".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.as_posix()}\n" for p in paths)
    if sys.argv[1:]==["--record"]:
        with target.open("x") as stream:
            stream.write(output)
    assert output==target.read_text()
    print(len(paths),"pre-existing dependencies")


if __name__=="__main__":
    main()
