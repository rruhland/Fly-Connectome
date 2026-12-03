"""Verify terminal shot credit on an independently reissued physical point."""
from unittest.mock import patch

from . import tt444_conditional_prior as player
from . import tt456_retained_returns as course
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes, return_reward


def run():
    source=player.path("held","frozen")
    original=next(r for r in _read(source)["rows"] if r["id"]==14209)
    deck=_read(player.ROOT/"held-plan.json")
    index,card=next((j,c) for j,c in enumerate(deck["assessment"]) if c["id"]==14209)
    # Record only the publicly visible score events on the native control clock.
    stream=[]
    with player.b.world() as world:
        arena=world[0];exchange=arena.exchange
        def score(*args,**kwargs):
            transition=exchange(*args,**kwargs)
            events=transition[-1]["events"]
            for e in events:
                if e["kind"]=="legal_return":
                    stream.append(dict(kind="legal_return",side=e["side"]))
                elif e["kind"]=="point":
                    stream.append(dict(kind="point",winner=e["winner"]))
            return transition
        with patch.object(arena,"exchange",score):
            actual=player.point(world,card,deck["shots"][str(card["id"])],player.Book(player.bank()["rows"]),
                                "frozen","held",index)
    for k in ("actions","events","placements"):
        if digest_json(actual[k])!=digest_json(original[k]):raise AssertionError(f"Changed physical {k}")
    strokes=rally_outcomes(stream)
    assert [z["reward"] for z in strokes]==[1.,1.]
    assert strokes[0]["powered"] and strokes[1]["won_on_return"] and not strokes[1]["powered"]
    assert grade_same(strokes,actual)
    # Regrade all pre-existing complete TT444 and TT448 games; count games per
    # executed role, since the same assigned start can occur under several actors.
    archive=[]
    for folder in (player.ROOT, course.motor.continued.ROOT):
        for path in sorted(folder.glob("*-*.json.gz")):
            if not path.name.startswith(("practice-","held-")):continue
            d=_read(path)
            if not isinstance(d,dict) or "rows" not in d:continue
            for row in d["rows"]:
                offers=rally_outcomes(row["events"])
                assert grade_same(offers,row)
                archive.append(offers)
    _write(course.ROOT/"reward-witness.json",dict(source=_hash(source),release=14209,
        public_stream=stream,earned=strokes,physical_controls=len(actual["actions"]),
        events_sha256=digest_json(actual["events"]),outcome=actual["events"][-1]["reason"],
        complete_games=len(archive),awarded=sum(z["legal"] for a in archive for z in a),
        answered=sum(z["powered"] for a in archive for z in a),won_on_return=sum(z["won_on_return"] for a in archive for z in a),
        absent_feeds=sum(not a for a in archive),no_feed_reward=return_reward(False,received=False)))


def grade_same(offers,row):
    d=row["placements"]["delivered"]
    return (len(offers)==len(d) and sum(z["reward"] for z in offers)==row["score"]["learner"]
            and all(z["legal"]==bool(o["near_landed"]) and z["powered"]==bool(o["near_landed"] and j+1<len(d))
                    for j,(z,o) in enumerate(zip(offers,d,strict=True))))


if __name__=="__main__":
    run()
