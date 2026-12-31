"""CL2085 developer-only responsive check. The portable player never imports this."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import ready_images78 as source, ready_transfer85_queue as pairing

ROOT = Path("artifacts/cl2085_ready_transfer")
ROLES = ("carry", "neutral", "reset")
ROOMS = tuple(f"{mode}-{i}" for mode in ("desk","shift") for i in range(2))


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def run(name):
    mode, i = name.split("-")
    i = int(i)
    files = [ROOT/"QUEUE.md", Path(__file__), Path(pairing.__file__), Path(source.__file__),
             source.ROOT/"summary.json"]
    pins = source.delivery.pins(files)
    assert pins[str(ROOT/"QUEUE.md")] == "62829f19e9bd5bf6d101b44344f4f22808da71527116c05ffb2ff566038c8da3"
    assert pins[str(source.ROOT/"summary.json")] == "b07bc24f73125954e570adfe90abcf80018ab0b7bf10897e5b4e17d8ebfc99f4"
    previous = json.loads((source.ROOT/"summary.json").read_bytes())["pins"]
    assert source.delivery.pins(map(Path, previous)) == previous
    data, params = source.app.weights()
    p, sight, kernel = source.setup(mode, i)
    agents = {k: source.app.start(data, "carry" if k == "carry" else "legacy") for k in ROLES}
    histories = {k: [] for k in ROLES}
    rows = []
    for j, v in enumerate(p):
        cache = {}
        for k, (stage, agent) in agents.items():
            setting = stage.propose()
            before = agent.save()
            state = stage.save()
            key = tuple(setting), encode(before)
            if key not in cache:
                camera = pairing.Latest(sight(j))
                row, observation = source.play.play(v, kernel, camera, agent, params, setting)
                drift = source.play.deflection(row["log"], observation)
                row.update(i=i, j=j, measured_lateral=drift, pairing=camera.differences)
                cache[key] = len(rows), observation, drift
                rows.append(row)
            index, observation, drift = cache[key]
            if k != "reset":
                agent.update(observation)
            stage.receive(drift, setting)
            histories[k].append(dict(index=index, before=before, after=agent.save(),
                                     trace=state, retained=stage.save()))
        if j == 0:
            assert histories["neutral"][-1]["index"] == histories["reset"][-1]["index"]
    return dict(rows=rows, histories=histories, pins=pins, name=name)


def main():
    import cv2
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    for name in ROOMS:
        start = process_time()
        path = ROOT/(name+".json.gz")
        content = encode(run(name))
        if args.record and not path.exists():
            with path.open("xb") as f:
                f.write(gzip.compress(content, mtime=0))
        assert gzip.decompress(path.read_bytes()) == content
        print(name, sha256(content).hexdigest(), round(process_time()-start, 2), flush=True)


if __name__ == "__main__":
    main()
