"""CL1989. Compare original and bounded iteration on identical contact arrays."""
from contextlib import nullcontext
from time import process_time
import json

from .court_speed_bench import ROOT, cpu, fingerprint
from .court_speed import enabled


def contacts(n):
    """Deterministic free spheres touching a plane, with no intersphere overlap."""
    import mujoco

    bodies = "".join(
        f'<body pos="{i*.2} 0 {.025 if i < n else .2}"><freejoint/>'
        '<geom type="sphere" size=".03"/></body>' for i in range(max(1, n)))
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="2 2 .05"/>'
        + bodies + '</worldbody></mujoco>')
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    if state.ncon != n:
        raise ValueError("Expected one contact per touching sphere")
    return model, state


def snapshot(data):
    """Digest the fields consumed by the native flight checks and referee."""
    rows = [(c.efc_address, c.geom.tobytes().hex(), c.pos.tobytes().hex(),
             c.frame.tobytes().hex()) for c in data.contact]
    if len(rows) != data.ncon:
        raise ValueError("Missed contacts")
    return fingerprint(rows)


def time_passes(data, count):
    start = process_time()
    for _ in range(count):
        for contact in data.contact:
            _ = contact.efc_address
    return process_time()-start


def bench(n, count=2000):
    model, data = contacts(n)
    initial = snapshot(data)
    rows = []
    for indexed in (False, True, True, False):
        with enabled() if indexed else nullcontext():
            if snapshot(data) != initial:
                raise ValueError("Contact order, values or number changed")
            rows.append(dict(indexed=indexed, cpu=time_passes(data, count)))
    timing = [sum(r["cpu"] for r in rows if r["indexed"] == indexed)*1e6/(2*count)
              for indexed in (False, True)]
    return dict(n=n, digest=initial, passes=count, rows=rows, stock_us=timing[0], indexed_us=timing[1])


if __name__ == "__main__":
    import mujoco
    result = dict(version=mujoco.__version__, contacts=[bench(n) for n in (0, 1, 8)], total_cpu=cpu())
    with (ROOT/"probe.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(result)
