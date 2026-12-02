"""Render the first enrolled game directly from the fixed twelve-game checkpoint."""
from pathlib import Path

from . import tt286_expanded_flight_audit as audit
from . import tt377_in_game_updates as test


def run():
    case=test._read(test.ROOT/"7428-comparison.json")
    source=test.course.MID
    doc=test._read(source)
    if test.digest_json(doc["rows"][0]) != case["immutable_live_row"]:
        raise ValueError("Live game changed")
    movie=test.ROOT/"media"/"7428-online"
    audit.movie(source,movie,"Online learning during the rally",case["id"])
    receipt=test._read(movie.with_suffix(".json"))
    if receipt["source_sha256"]!=test._hash(source) or receipt["summary"]["legal"]!=case["updating"]["score"][0]:
        raise ValueError("Rendered replay did not reproduce the scored live point")


if __name__=="__main__":
    run()
