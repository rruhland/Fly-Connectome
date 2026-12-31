"""CL1962. Extra camera observations on replay of physically identical games."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import rival_rgb

ROOT = Path("artifacts/cl1962_rival_rgb")
PLAN = ROOT/"PROTOCOL.md"


def dump(path,data):
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


@contextmanager
def lens(a):
    import mujoco
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.,1.15,1.05]
    camera.azimuth = 90.
    camera.distance = 2.15
    camera.elevation = -89.999
    with mujoco.Renderer(a.model,height=480,width=640) as renderer:
        def capture():
            a._color_roles()
            mujoco.mj_kinematics(a.model,a.data)
            mujoco.mj_camlight(a.model,a.data)
            renderer.update_scene(a.data,camera=camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            return renderer.render()
        yield capture


def replay_game(a,capture,w,game):
    requests = game["requests"]
    p, = game["points"]
    views,near = {},{}
    for j in range(1,len(requests)):
        start = requests[j-1]["recovery"]+4
        end = requests[j]["tick"]
        for tick in range(start,end):
            near[tick] = j
    original = a.exchange
    t = 0

    def tap(*args,**kwargs):
        nonlocal t
        if t in near and t%2==0:
            views[t] = rival_rgb.inclination(capture())
        t += 1
        return original(*args,**kwargs)
    with patch.object(a,"exchange",tap):
        result = w.replay(a,p,p["opening_count"])
    rows = []
    for j in range(1,len(requests)):
        start = requests[j-1]["recovery"]+4
        end = requests[j]["tick"]
        assert start<end
        ack = next(k for k in range(start,end) if p["obs"][k][0])
        rows.append(dict(start=start,end=end,credit=ack,ball=[x[1] for x in p["obs"][start:end]],
                         blade=[views.get(k) for k in range(start,end)],label=requests[j]["choice"]["f"]))
    return dict(audit=result,rows=rows)


def run(panel):
    import cv2
    cv2.setNumThreads(1)
    sys.setrecursionlimit(7000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from . import offer_capture as cap, stroke_states as source, stroke_phase_native as ph
    from scripts.experimental.tt4_transfer_trial import _read
    start = process_time()
    stand = cap.game.cap.opening.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    path = source.PANELS[(909,914).index(panel)]
    games = ph.read(path)["games"]
    inputs = [PLAN,path,plan,Path(__file__),*[Path(m.__file__) for m in
              (w,w.W,w.G.S.C.speed,far,rival_rgb,cap,stand,cap.game.cap.opening,source,ph)]]
    recorded = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)["ready"]) as (a,_),
          patch.object(w.N,"S",far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        cap.game.cap.opening.geometry(a.model,"stock")
        a.max_steps=1000000
        with lens(a) as capture:
            for i,g in enumerate(games):
                data = replay_game(a,capture,w,g)
                recorded.append(data)
                print(i,len(data["rows"]),sum(sum(x is not None for x in r["blade"])
                      for r in data["rows"]),round(process_time()-start,2),flush=True)
    assert len(recorded)==24 and sum(len(r["rows"]) for r in recorded)==(159 if panel==909 else 113)
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in inputs}
    dump(ROOT/f"camera-{panel}.json.gz",dict(games=recorded,pins=pins,cpu=process_time()-start))


if __name__=="__main__":
    run(int(sys.argv[1]))
