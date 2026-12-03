"""Independently replay the final repaired practice point and film its native score."""
from bisect import bisect_right
from contextlib import closing
import subprocess
from unittest.mock import patch

from PIL import Image, ImageDraw

from . import tt437_terminal_learning as study
from .tt19_view_full_game import digest_json
from .tt29_vision_replay import BROADCAST, font, start_renderer
from .tt37_opponent_audit import CourtClearance, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write


def replay():
    root, game = study.ROOT, study.course
    model = _read(root/"model.json")
    src = root/f"learned-{len(model['lessons'])}.json.gz"
    trial = _read(src)
    d = _read(study.START/"held-trained.json.gz")
    card, shot = d["cards"][0], d["rows"][0]["shot"]
    mv = root/"practice-rally.mp4"
    temp = mv.with_suffix(".tmp.mp4")
    width, height = BROADCAST
    width, height = width//2*2, (height+61)//2*2
    times = [e["time"] for e in trial["events"] if e["kind"]=="legal_return" and e["side"]==1][1:]
    assert len(times) == trial["own"]
    interventions = [o["tick"] for o in trial["observations"] if o["activated"]]
    with (game.C.speed.enabled(), game.MP.centered(d["ready"]), patch.object(game.C.core, "draw", game.C.central_draw),
          closing(game.C.core.arena()) as arena, closing(game.C.core.arena(detail="cad")) as cad,
          closing(start_renderer(arena)) as view):
        guarded(arena, CourtClearance(cad.model, articulated=True))
        arena.launch(shot, card=card)
        arena.partner.reset(seed=card["seed"])
        fonts = [font(21, True), font(15, False)]
        process = subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",
                                    f"{width}x{height}","-r","30","-i","pipe:0","-an","-c:v","libx264",
                                    "-preset","veryfast","-threads","1","-pix_fmt","yuv420p","-movflags",
                                    "+faststart",str(temp)], stdin=subprocess.PIPE)
        try:
            for tick, action in enumerate(trial["actions"]):
                if tick % 2 == 0:
                    frame = Image.new("RGB", (width, height), "#172329")
                    frame.paste(Image.fromarray(arena.render_broadcast(view)), (0,60))
                    draw = ImageDraw.Draw(frame)
                    score = bisect_right(times, arena.data.time+1e-8)
                    draw.text((14,4), "SO-101   |   Learned practice rally", font=fonts[0],fill="white")
                    draw.text((width-15,4), f"{score} arm returns", anchor="rt", font=fonts[0],fill="#96e9c2")
                    active = any(0 <= tick-t < 32 for t in interventions)
                    label = "Local joint correction active" if active else "Direct camera and encoder feedback"
                    draw.text((15,34), label, font=fonts[1],fill="#cfe0e6")
                    draw.text((width-15,34), f"{arena.data.time:.1f} s", anchor="rt",font=fonts[1],fill="white")
                    process.stdin.write(frame.tobytes())
                arena.exchange(action, game.MP.FAR_COMMAND)
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Could not encode the physical replay")
            verify_clearance(arena)
            clearance = arena.clearance_result()
            if (digest_json(arena.events)!=digest_json(trial["events"]) or
                digest_json(arena.point_placements())!=digest_json(trial["placements"]) or
                arena.launches!=1 or clearance["penetration_samples"] or arena.events[-1]["kind"]!="point"):
                raise ValueError("Replay differed from actual full game or failed clearance")
            for request in trial["placements"]["requested"]:
                assert request["target"]==list(game.C.central_draw(card, request["leg"]))
            temp.replace(mv)
            _write(root/"witness.json",dict(own=trial["own"],far=trial["far"],commands=len(trial["actions"]),
                    simulation_s=arena.data.time,source=_hash(src),movie=_hash(mv),event_sha256=digest_json(arena.events),
                    clearance=clearance,raw_selection_ticks=interventions))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            temp.unlink(missing_ok=True)


if __name__=="__main__":
    replay()
