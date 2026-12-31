"""Recover CL2030 calibration and held states strictly from published development decks."""

from hashlib import sha256
import json
from pathlib import Path

from . import rally_mixture as model

ROTATED = Path("artifacts/tt301_rotated_releases/protocol.json")
RAW_SHA256 = "300f4bf19556dd8eb69663f46de7f642008048b746321cc98754150a4e0e1237"
PUBLIC = "https://github.com/google-deepmind/competitive_robot_table_tennis/tree/54cf18e41a8f134d98ad38710001ed50aabb8ebc"
LICENSE = "© 2025 Google LLC, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/"
LICENSE += " Measurements turned 180 degrees about vertical by TT301. CL2030 mixes rows synthetically."


def read(path, pins):
    raw = path.read_bytes()
    pins[str(path)] = sha256(raw).hexdigest()
    return json.loads(raw)


def measurements(rosters, pins):
    shots, origins = [], []
    for i in rosters:
        path, = Path("artifacts").glob(f"tt{i}_cl*_roster/allocation.json")
        deck = read(path, pins)["deck"]
        ids = [str(card["id"]) for card in deck["assessment"]]
        if set(ids) != set(deck["shots"]) or len(set(ids)) != len(ids):
            raise ValueError(f"Unexpected assessment set in {path}")
        for key in ids:
            row = deck["shots"][key]
            if (str(row["id"]) != key or set(row) != {"id", *model.FIELDS}
                    or model.fingerprint(row) != deck["fingerprints"][key]):
                raise ValueError(f"Historical fingerprint mismatch in {path}")
            shots.append(row)
        origins.append(dict(path=str(path), count=len(ids)))
    return shots, origins


def training():
    pins = {}
    record = read(ROTATED, pins)
    if record["source_sha256"] != RAW_SHA256 or tuple(record["axes"]) != model.FIELDS:
        raise ValueError("Unexpected measurement source")
    shots, origins = measurements(range(2400, 2428), pins)
    return dict(schema=model.SCHEMA, public=PUBLIC, source_sha256=RAW_SHA256,
                license=LICENSE, fields=list(model.FIELDS), bounds=record["bounds"],
                pins=pins, origins=origins, shots=shots)


def held(training_shots):
    pins = {}
    shots, origins = measurements(range(2428, 2436), pins)
    joined = training_shots + shots
    if (len(shots) != 160 or len({s["id"] for s in joined}) != len(joined)
            or len({model.fingerprint(s) for s in joined}) != len(joined)):
        raise ValueError("Repeated or missing historical state")
    return shots, origins, pins


if __name__ == "__main__":
    data = training()
    with model.CALIBRATION.open("xb") as f:
        f.write(model.canonical(data) + b"\n")
    print(model.digest(data))
