"""CL2084. Observation support, simulated optics and mechanical counterexample."""
import time
import numpy as np

from .blade_clock84 import NAMES, motion, frame
from .blade_clock84_replay import save, sources
from . import measured_mirror_score as source

OFFSETS = np.array([-.050, 0., .050])
RIG = source.camera.Rig()
SIDE = RIG.table()
WRIST = RIG.wrist(source.camera.Frame(None, np.zeros(3), np.eye(3)))


def resolved(name, base, normal, t):
    dt = np.diff(t)
    shifts = np.vstack([np.zeros(4), motion(name, np.diff(base[:, 2])/dt, dt)])
    face, r, hand, axes = frame(base, normal, shifts)
    points = face[:, None, :] + OFFSETS[:, None]*r[:, None, :, 1]
    velocity = np.einsum("ik,ijk->ij", r[1:, :, 2], np.diff(points, axis=0)) / dt[:, None]
    return face, r, hand, axes, shifts, points, velocity


def projections(name, base, normal, t):
    face, r, hand, axes, shifts, points, velocity = resolved(name, base, normal, t)
    background = np.broadcast_to([0., .12, .08], (len(face), 1, 3))
    targets = np.concatenate([points, background], axis=1)
    local = np.einsum("ijk,imj->imk", axes, targets - hand[:, None])
    side_px = SIDE.project(points)
    wrist_px = WRIST.project(local)
    assert side_px is not None and wrist_px is not None
    for image, lens in ((side_px, SIDE), (wrist_px, WRIST)):
        assert np.all(image > 0.) and np.all(image < [lens.width, lens.height])
    fields = dict(side_y=side_px[:, 1, 1], side_chord=side_px[:, 2, 1]-side_px[:, 0, 1],
                  wrist_y=wrist_px[:, 1, 1], wrist_background=wrist_px[:, 3, 1],
                  wrist_chord=wrist_px[:, 2, 1]-wrist_px[:, 0, 1])
    return fields, shifts


def supported(record, images):
    """All hypothetical exposures must fit the recorded support."""
    t = record.motion.time_s
    stamps = np.array([float(r["frame_ms"]) for r in images if int(r["face"])])*.001
    stamps = stamps[(stamps >= .063) & (stamps <= t[-1] + .017)]
    exposure = stamps[None, :, None] - np.array([.030, .040, .050])[:, None, None] + np.linspace(-.013, .013, 5)
    hold = np.zeros(len(stamps), bool)
    quiet = np.zeros(len(stamps), bool)
    for i in range(1, len(stamps)):
        if stamps[i] - stamps[i-1] > .065:
            continue
        begin, end = exposure[:, i-1].min(), exposure[:, i].max()
        a = max(int(np.searchsorted(t, begin, side="right")) - 1, 0)
        b = int(np.searchsorted(t, end))
        # Require the same reference before the earliest sample and through
        # every interval, and all bracketing pitch readings for the quiet case.
        if a and not np.diff(record.requested[a-1:b], axis=0).any():
            hold[i] = True
            quiet[i] = not np.diff(record.motion.pitch_deg[a:b+1], axis=0).any()
    return exposure, hold, quiet


def tape(record, images):
    q = record.motion
    exposures, hold, quiet = supported(record, images)
    t = np.unique(np.r_[np.arange(0., q.time_s[-1], .001), q.time_s])
    center, normal = source.model.kinematics(q.pitch_deg)
    base, z = [np.stack([np.interp(t, q.time_s, b) for b in a.T], axis=1) for a in (center, normal)]
    z /= np.linalg.norm(z, axis=1)[:, None]
    records = {}
    for name in NAMES:
        fields, shifts = projections(name, base, z, t)
        images = {k: np.interp(exposures, t, values).mean(axis=2) for k, values in fields.items()}
        records[name] = dict(images=images, max_normal_mm=float(1000 * abs(shifts[:, 0]).max()),
                             max_tilt_deg=float(np.rad2deg(abs(shifts[:, 2]).max())))
    return records, hold, quiet


def optics():
    visible = source.records("optical")
    later = [r for r in source.motors() if r.key >= 51]
    rows = [tape(r, [s for s in visible if int(s["id"]) == r.key]) for r in later]
    summary = dict(ids=[r.key for r in later], count=[len(h) for _, h, _ in rows],
                   held_pairs=[int(h.sum()) for _, h, _ in rows], quiet_pairs=[int(q.sum()) for _, _, q in rows])
    contrasts = {}
    for a, b in (("desk_shift", "desk_pitch"), ("strong", "blade_only"), ("rigid", "strong"),
                 ("rigid", "desk_pitch"), ("mild", "strong")):
        difference = {}
        for field in rows[0][0][a]["images"]:
            u, v = (np.concatenate([record[name]["images"][field] for record, _, _ in rows], axis=1)
                    for name in (a, b))
            delta = abs(u[1] - v[1])
            # Let the competing explanation use a different age at every
            # exposure. Reported lower bound only over the three sampled ages.
            best = np.min(abs(u[1] - v), axis=0)
            difference[field] = dict(median=float(np.median(delta)), peak=float(np.max(delta)),
                                     over_1px=int((delta > 1.).sum()),
                                     after_age_ambiguity=int((best > 1.).sum()))
        contrasts[f"{a}_{b}"] = difference
    by_model = {}
    for name in NAMES:
        model = [s[name] for s, _, _ in rows]
        changes = [abs(np.diff(m["images"]["side_y"][1])) for m in model]
        retained = np.concatenate([c[h[1:]] for c, (_, h, _) in zip(changes, rows, strict=True)])
        still = np.concatenate([c[q[1:]] for c, (_, _, q) in zip(changes, rows, strict=True)])
        by_model[name] = dict(max_local_mm=[m["max_normal_mm"] for m in model],
                              max_pitch_deg=[m["max_tilt_deg"] for m in model],
                              max_hold_px=float(retained.max()) if len(retained) else None,
                              quiet_px=still.tolist())
    return dict(support=summary, differences=contrasts, models=by_model)


def probe():
    """Kinematic frequency response only, without a servo or an actual ball."""
    t = np.arange(1501) / 1000.
    angle = 20.*(2*np.pi/4096.) * np.sin(2*np.pi*4.6*np.minimum(1., t))
    sine, cosine = np.sin(angle), np.cos(angle)
    base = np.stack((t*0, .220*(cosine-1.), .220*sine), axis=1)
    normal = np.stack((t*0, -sine, cosine), axis=1)
    out = {}
    for name in NAMES:
        face, r, hand, axes, shift, _, v = resolved(name, base, normal, t)
        inside = slice(500, 1000)
        tail = face[1000:, 2]
        normal_y = normal[:, 1] * shift[:, 0]
        along_y = face[:, 1] - base[:, 1] - normal_y
        out[name] = dict(max_inward_mm=float(1000*abs(shift[:, 0]).max()),
                         max_pitch_deg=float(np.rad2deg(abs(shift[:, 2]).max())),
                         max_normal_y_mm=float(1000*abs(normal_y).max()),
                         max_arc_y_mm=float(1000*abs(along_y).max()),
                         peak_mm_s=(1000 * abs(v[inside]).max(0)).tolist(),
                         tail_peak_mm_s=(1000 * abs(v[1000:]).max(0)).tolist(),
                         tail_travel_mm=float(1000*abs(np.diff(tail)).sum()),
                         last_100ms_mm=float(1000*np.ptp(tail[-101:])))
    return out


def ambiguity():
    """Two real unit normals, one incoming and one outgoing translation.

    Solve for the normal restitution and spin needed for the same impulse.
    Both fall inside the sticking cone of the thin shell law.
    """
    velocity = np.array([0., -1.1])   # y, z in m/s
    surface = np.array([0., .12])
    rel = velocity - surface
    theta = np.deg2rad([2., 4.])
    normals = np.stack([-np.sin(theta), np.cos(theta)], axis=1)
    tangent = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    # The center is 26 mm above both planes at the encounter.
    center = .026 * normals.sum(0) / (1. + normals[0] @ normals[1])
    impulse = -1.67 * (normals[0] @ rel) * normals[0]
    results = []
    for n, y in zip(normals, tangent, strict=True):
        e = float((n @ impulse)/(-n @ rel)-1.)
        # Angular speed about +x at contact adds R*spin along the tangent.
        spin = float((-(y @ impulse)/.4 - (rel @ y)) / .020)
        linear = -(1+e) * (n @ rel) * n
        friction = -.4 * (rel @ y + .020*spin) * y
        assert np.linalg.norm(friction) <= .19*np.linalg.norm(linear) and 0 < e < 1
        assert abs(center @ n - .026) < 1.e-12
        results.append(dict(restitution=e, spin_rad_s=spin, normal_delta=linear.tolist(),
                            tangent_delta=friction.tolist(), outgoing=(velocity + linear + friction).tolist()))
    np.testing.assert_allclose(results[0]["outgoing"], results[1]["outgoing"], atol=1e-12, rtol=0)
    return dict(angles_deg=np.rad2deg(theta).tolist(), center_yz=center.tolist(), cases=results)


def run():
    start = time.process_time()
    sources()
    save("views.json", dict(optics=optics(), probe=probe(), ambiguity=ambiguity()))
    print("Camera and mechanical checks CPU seconds", round(time.process_time()-start, 3))


if __name__ == "__main__":
    run()
