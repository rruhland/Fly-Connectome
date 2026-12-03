"""Replay a novel opening before and after single-stream motor practice."""
from bisect import bisect_right
from contextlib import closing
import subprocess

from PIL import Image, ImageDraw

from . import tt444_conditional_prior as study
from .tt19_view_full_game import digest_json
from .tt29_vision_replay import BROADCAST, font, start_renderer
from .tt37_opponent_audit import CourtClearance, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write


def render(release=6497):
    destination = study.ROOT / f"opening-{release}.mp4"
    temporary = destination.with_suffix(".tmp.mp4")
    deck = _read(study.ROOT / "held-plan.json")
    card = next(card for card in deck["assessment"] if card["id"] == release)
    shot = deck["shots"][str(release)]
    width, picture_height = BROADCAST
    height = (picture_height + 69) // 2 * 2
    styles = font(20, True), font(15, False)
    proof = {}
    try:
        with subprocess.Popen([
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", "30", "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-threads", "1", "-pix_fmt", "yuv420p", "-movflags",
            "+faststart", str(temporary),
        ], stdin=subprocess.PIPE) as encoder:
            for role, title in (("frozen", "Before practice"), ("cold", "After 24 practice points")):
                source = study.path("held", role)
                game = next(r for r in _read(source)["rows"] if r["id"] == release)
                landed = [p["landing"] for p in game["score"]["shots"] if p["side"] == 1]
                with (study.b.world() as (arena, _), closing(start_renderer(arena)) as camera,
                      closing(study.C.core.arena(detail="cad")) as cad):
                    guarded(arena, CourtClearance(cad.model, articulated=True))
                    arena.launch(shot, card=card)
                    arena.partner.reset(seed=card["seed"])

                    def frame():
                        t = float(arena.data.time)
                        plate = Image.new("RGB", (width, height), "#162329")
                        plate.paste(Image.fromarray(arena.render_broadcast(camera)), (0, 69))
                        pen = ImageDraw.Draw(plate)
                        pen.text((14, 6), title, font=styles[0], fill="white")
                        count = bisect_right(landed, t + 1e-8)
                        pen.text((width-14, 6), f"Arm returns  {count}", anchor="rt",
                                 font=styles[0], fill="#92e4bd")
                        pen.text((14, 37), "Same unseen opening  ·  Normal simulation speed",
                                 font=styles[1], fill="#dae6e9")
                        pen.text((width-14, 37), f"{t:.1f} s", anchor="rt", font=styles[1], fill="white")
                        return plate.tobytes()

                    for tick, action in enumerate(game["actions"]):
                        if tick % 2 == 0:
                            encoder.stdin.write(frame())
                        arena.exchange(action, study.MP.FAR_COMMAND)
                    verify_clearance(arena)
                    if (arena.launches != 1 or arena.events[-1]["kind"] != "point"
                            or digest_json(arena.events) != digest_json(game["events"])
                            or digest_json(arena.point_placements()) != digest_json(game["placements"])
                            or len(landed) != game["score"]["learner"]):
                        raise ValueError("The physical replay diverged from the original held game")
                    ending = frame()
                    for _ in range(18):
                        encoder.stdin.write(ending)
                    proof[role] = dict(source_sha256=_hash(source), events=digest_json(arena.events),
                                       own=len(landed), clearance=arena.clearance_result(),
                                       commands=len(game["actions"]), simulated_seconds=float(arena.data.time))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoding failed")
        temporary.replace(destination)
        _write(destination.with_suffix(".json"), dict(release=release, roles=proof, fps=30,
               playback_speed=1, ending_freeze_frames=18, movie_sha256=_hash(destination)))
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    render()
