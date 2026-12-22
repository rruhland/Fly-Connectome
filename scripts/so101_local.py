"""Read saved LeLab configuration only. No camera, network or motor access."""
import argparse
from hashlib import sha256
import json
from tempfile import TemporaryDirectory
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inspect_profile(sandbox):
    name = "SO-101-Arm"
    state = sandbox / "state"
    home = state / ".cache/huggingface/lerobot"
    robot = read(home / "robots" / f"{name}.json")
    calibration = read(home / "calibration/robots/so_follower" / robot["follower_config"])
    alignment = read(state / "cartesian" / f"{name}.json")
    model = sandbox / "repos/leLab/frontend/public/so-101-urdf/urdf/so101_new_calib.urdf"
    camera = read(sandbox / "config/this-arm/follow-camera-2026-11-10.json")
    return {
        "saved_profile": robot["name"],
        "saved_follower_port": robot["follower_port"],
        "cameras": [{k: c[k] for k in ("name", "width", "height", "fps")} for c in robot["cameras"]],
        "alignment_verified_in_file": alignment["verified"],
        "alignment_id_matches_contents": alignment["id"] == fingerprint(
            {k: v for k, v in alignment.items() if k != "id"}
        ),
        "alignment_matches_calibration": alignment["calibration_hash"] == fingerprint(calibration),
        "alignment_matches_model": alignment["model_hash"] == sha256(model.read_bytes()).hexdigest(),
        "wrist_profile_matches_calibration": camera["encoder_calibration_hash"] == fingerprint(calibration),
        "wrist_profile_matches_alignment_id": camera["encoder_alignment_id"] == alignment["id"],
    }


def camera_pair(folder, external, wrist):
    """Load a saved agent_control.observe packet in detector order, ignoring absolute paths."""
    import numpy as np
    from PIL import Image

    cameras = read(folder / "observation.json")["cameras"]
    frames, stamps, ids = [], [], set()
    for label in (external, wrist):
        found = [(i, c) for i, c in enumerate(cameras) if c["label"] == label]
        if len(found) != 1 or found[0][1]["camera_id"] in ids:
            raise ValueError(f"{folder}: expected one distinct camera named {label!r}")
        index, camera = found[0]
        ids.add(camera["camera_id"])
        stamps.append(camera["captured_at_ms"])
        with Image.open(folder / f"camera-{index}.jpg") as image:
            if image.size != (640, 480):
                raise ValueError(f"{folder}: expected a 640x480 image from {label!r}")
            frames.append(np.asarray(image.convert("RGB")))
    return np.stack(frames), stamps[1] - stamps[0]


def views(root, external, wrist):
    """Static visibility only. Browser timestamps do not establish synchronized exposures."""
    import numpy as np
    from .continual import view_margin

    samples = {}
    with TemporaryDirectory() as tmp:
        for kind in ("held", "empty"):
            folder = Path(tmp) / kind
            folder.mkdir()
            samples[kind] = []
            for index, packet in enumerate(sorted((root / kind).glob("*/observation.json"))):
                frames, delta = camera_pair(packet.parent, external, wrist)
                np.save(folder / f"{index:06}.npy", frames)
                samples[kind].append(dict(folder=packet.parent.name, wrist_minus_external_ms=delta))
            if not samples[kind]:
                raise ValueError(f"Missing {kind} observations in {root}")
        return dict(view_margin.screen(tmp), samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="Compare saved LeLab calibration files")
    profile.add_argument("--sandbox", type=Path, default=Path("../SO-101-Sandbox"))
    pairs = commands.add_parser("views", help="Check saved LeLab image pairs under WSL")
    pairs.add_argument("root", type=Path)
    pairs.add_argument("--external", default="Tabletop View")
    pairs.add_argument("--wrist", default="Arm View")
    args = parser.parse_args()
    if args.command == "profile":
        report = inspect_profile(args.sandbox)
    else:
        report = views(args.root, args.external, args.wrist)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report.get("clean") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
