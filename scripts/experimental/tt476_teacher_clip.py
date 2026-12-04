"""Film the actual 100th teacher return at real playback speed."""
from bisect import bisect_right
from contextlib import closing
from subprocess import PIPE, Popen
from unittest.mock import patch

from PIL import Image, ImageDraw

from . import tt476_reissue as verifier
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import mujoco
from .tt29_vision_replay import font
from .tt4_transfer_trial import _hash, _read, _write


def render():
    source = verifier.SOURCE / "teacher" / "009.json.gz"
    record = _read(source)["record"]
    plan = _read(verifier.SOURCE / "protocol.json")
    motor = verifier.witness.motor
    card = record["placements"]["card"]
    times = verifier.witness.native_stats(record["events"])["near_score_times"]
    start, stop = times[96] - .2, times[103] + .5
    path = verifier.ROOT / "teacher-return-100.mp4"
    temp = path.with_suffix(".tmp.mp4")
    frames = 0
    with (motor.C.speed.enabled(), motor.MP.centered(plan["ready"]),
          patch.object(motor.C.core, "draw", motor.draw),
          closing(motor.C.core.arena()) as arena, verifier.opponent.enabled([])):
        arena.launch(record["shot"], card=card)
        arena.partner.reset(seed=card["seed"])
        arena.model.vis.global_.offwidth = max(arena.model.vis.global_.offwidth, 720)
        arena.model.vis.global_.offheight = max(arena.model.vis.global_.offheight, 540)
        arena.model.vis.quality.offsamples = 0
        args = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "720x588", "-r", "20", "-i", "-", "-an", "-c:v", "libx264",
                "-threads", "1", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(temp)]
        with closing(mujoco.Renderer(arena.model, height=540, width=720)) as renderer:
            encoder = Popen(args, stdin=PIPE)
            labels = font(17, True), font(14, False)
            try:
                for tick, action in enumerate(record["actions"]):
                    time = float(arena.data.time)
                    if tick % 3 == 0 and start <= time <= stop:
                        frame = Image.new("RGB", (720, 588), "#19242a")
                        frame.paste(Image.fromarray(arena.render_broadcast(renderer)), (0, 48))
                        draw = ImageDraw.Draw(frame)
                        draw.text((12, 4), "Planning teacher vs. reactive opponent", font=labels[0], fill="white")
                        draw.text((12, 27), "SO-101 simulation   /   real-time excerpt", font=labels[1], fill="#c5d7df")
                        count = bisect_right(times, time)
                        draw.text((708, 4), f"Arm returns   {count}", anchor="rt", font=labels[0], fill="#88ecca")
                        draw.text((708, 27), f"{time:.1f} s", anchor="rt", font=labels[1], fill="white")
                        encoder.stdin.write(frame.tobytes())
                        frames += 1
                    arena.exchange(action, motor.MP.FAR_COMMAND)
                encoder.stdin.close()
                if encoder.wait() or frames < 20:
                    raise RuntimeError("Native clip encoding failed")
                if (digest_json(arena.events) != digest_json(record["events"]) or
                        digest_json(arena.point_placements()) != digest_json(record["placements"])):
                    raise ValueError("Rendered point diverged from actual measured play")
                temp.replace(path)
            finally:
                if encoder.poll() is None:
                    encoder.kill()
                    encoder.wait()
                temp.unlink(missing_ok=True)
    _write(verifier.ROOT / "clip.json", dict(source=str(source), source_sha256=_hash(source),
           fps=20, frames=frames, start_s=start, end_s=stop, speed=1., sha256=_hash(path)))


if __name__ == "__main__":
    render()
