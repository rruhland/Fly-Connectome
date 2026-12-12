"""Native table calibration with a level incoming normal and a fixed arm reference."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from . import tt1060_bounce_world as B, tt1064_clear_grasp as grip
from . import tt1066_collision_transfer as C, tt1067_return_skill as T
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt1510_gentle_feed")
HOME = (.021112, .713957, -.635106, -1.649647, -.757781, -.10)


class Table(B.RallyArena):
    def _arm_home(self, side):
        return (HOME, ()) if side == 1 else super()._arm_home(side)


def table():
    with grip.longer_neck():
        a = Table(width=320, height=240, motor_envelope=True, velocity_guard=True, rate_scale=.8)
    for label, side in (("left", -1), ("right", 1)):
        camera = a.model.camera(B.CAMERAS[label][0])
        camera.pos[:] = (side * .53, -.57, 1.50)
        camera.fovy[0] = 56.
        axes = B._camera_axes(camera.pos, np.array([0., -.90, 1.10]))
        B.mujoco.mju_mat2Quat(camera.quat, np.ascontiguousarray(axes).ravel())
    return a


def offer(speed, height, vz, x=0., i=0):
    return dict(id=151000+i, pos_x=x, pos_y=.12, pos_z=height-.76,
                vel_x=0., vel_y=-speed, vel_z=vz, w_vel_x=0., w_vel_y=0., w_vel_z=0.)


def observe(a, renderer, lenses, shot):
    a.launch(shot)
    digest = sha256()
    history = []
    for j in range(64):
        frames = renderer.capture()
        for name in ("left", "right"):
            digest.update(frames[name].tobytes())
        p = B.triangulate(frames, lenses)
        history.append([None if p is None else p.tolist(), a.joints.tolist()])
        _, _, done, cap, _ = a.step(np.zeros(6), render=False)
        if done or cap:
            break
    return history, digest.hexdigest()


def estimate(history):
    """Fit the inbound track through the optical reversal. No event data."""
    valid = [(i, np.array(p)) for i, (p, _) in enumerate(history) if p is not None]
    if not valid:
        return
    t, p = min(valid, key=lambda z: z[1][1])
    pre = [[i, *x] for i, x in valid if i <= t-2][-6:]
    post = [[i, *x] for i, x in valid if i >= t+4][:6]
    if len(pre) < 5 or len(post) < 5:
        return
    g = np.array([0., 0., -9.81])
    p0, v = T.ballistic(pre, 9.81)
    outgoing, velocity = T.ballistic(post, 9.81)
    if v[1] >= -.85 or velocity[1] <= .85:
        return
    ticks = []
    for i, (_, q) in enumerate(history[:t+3]):
        dt = (i-pre[-1][0])/60
        x = np.r_[p0 + dt*v + .5*g*dt**2, v + g*dt] if i >= pre[-1][0] else None
        ticks.append(dict(x=x, q=q))
    w = dict(t=0, ticks=ticks, outgoing=[[post[-1][0], np.r_[outgoing, velocity]]])
    sample = C.sample(C.A.Arm(), w)
    if sample:
        return dict(pair=sample, response=sample[1]/sample[0], reversal=t)


def offers():
    # Teacher selection from a coarse speed and height sweep at x=0.
    grid = [(1.7, 1.60), (1.9, 1.48), (2.1, 1.34), (2.4, 1.36), (2.6, 1.50), (2.7, 1.54)]
    return [offer(s, h, -1., x, 2*i+j) for i, (s, h) in enumerate(grid)
            for j, x in enumerate((-.005, .005))]


def audit(events):
    """Evaluator only. Native contact geometry and table-side checks."""
    contacts = [r for r in events if r["kind"] == "contact" and r["side"] == 1]
    if len(contacts) != 1:
        return dict(contact_count=len(contacts))
    r, = contacts
    incoming = any(v["kind"] == "legal_return" and v["side"] == -1
                   and v["time"] < r["time"] for v in events)
    clean = not any(v["kind"] in ("grip_release", "net") for v in events)
    detached = any(v["kind"] == "separation" and v["collider"] == "learner_racket"
                   and v["time"] > r["time"] for v in events)
    d = np.subtract(r["location"], r["racket"])
    return dict(contact_count=1, incoming=incoming, clean=clean, detached=detached,
                offset_xz_mm=float(np.linalg.norm(d[[0, 2]])*1000),
                incoming_y_mps=-r["incoming"][1])


def run():
    from time import process_time
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    a = table()
    lenses = B.Rig.from_arena(a).fixed
    renderer = B.StereoRenderer(a)
    rows = []
    try:
        for shot in offers():
            h, digest = observe(a, renderer, lenses, shot)
            fit = estimate(h)
            events = a.events.copy()
            # Reissue the fixed zero increments from a fresh launch, without rendering.
            a.launch(shot)
            for _ in h:
                a.step(np.zeros(6), render=False)
            assert a.events == events
            physical = audit(events)
            f = ROOT / f"feed-{shot['id']}.json.gz"
            _write(f, dict(shot=shot, history=h, rgb_sha256=digest, events=events))
            rows.append(dict(source=str(f), sha256=_hash(f), fit=fit, physical=physical))
            print(shot["id"], fit, physical, round(process_time()-start, 2), flush=True)
    finally:
        renderer.close()
        a.close()
    fits = [v["fit"] for v in rows if v["fit"]]
    responses = [v["response"] for v in fits]
    report = dict(rows=rows, accepted=len(fits), median_response=float(np.median(responses)),
                  median_approach=float(np.median([v["pair"][0] for v in fits])),
                  code=_hash(Path(__file__)), body=_hash(C.A.MODEL))
    _write(ROOT / "summary.json", report)


if __name__ == "__main__":
    run()
