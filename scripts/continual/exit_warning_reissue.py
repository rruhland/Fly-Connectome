"""CL436. Audit every archived public command, optical cue and estimate."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from .exit_warning import ROOT, STREAMS, digest


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import phase_preview as queued, experience_attention as ordinary

    start = process_time()
    files = {Path(__file__), ROOT/"results.json", body.MODEL}
    results = json.loads((ROOT/"results.json").read_bytes())
    assert all(digest(k) == v for k, v in results["pins"].items())
    counts = {}
    for name, path in STREAMS.items():
        with gzip.open(path) as f:
            data = json.load(f)
        active = name == "queued"
        module = queued if active else ordinary
        total = 0
        with module.context():
            if active:
                arm = body.Arm()
                train, mats, _ = queued.play.parameters(arm, files)
                agent = queued.Rally(arm, data["role"], train, mats)
            else:
                agent = ordinary.Rally(data["role"], ordinary.fit.load(files))
            for i, game in enumerate(data["games"]):
                agent.begin((-1, 1)[i%2])
                for point in game["points"]:
                    agent.point()
                    for t, ((receipt, x, q, ref), u) in enumerate(zip(point["obs"], point["actions"], strict=True)):
                        if active:
                            j = t-queued.previous.SCHEDULE[i//4]
                            packet = point["obs"][j][1] if j >= 0 else None
                            rays = point["rays"][j] if j >= 0 else None
                            cmd = agent.control(receipt, packet, np.asarray(q), np.asarray(ref), rays)
                            assert point["ages"][t] == agent.player.delay.age
                        else:
                            cmd = agent.step(receipt, x, np.asarray(q), np.asarray(ref))
                        np.testing.assert_array_equal(u, np.r_[cmd, 0.])
                        total += 1
                assert game["requests"] == agent.requests
        counts[name] = total
        files.update((path, Path(module.__file__)))
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}
    return dict(commands=counts, cpu=process_time()-start, pins=pins)


if __name__ == "__main__":
    data = report()
    (ROOT/"reissue.json").write_text(json.dumps(data, separators=(",", ":"))+"\n")
    print(data["commands"], data["cpu"])
