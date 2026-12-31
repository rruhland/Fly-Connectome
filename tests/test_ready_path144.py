"""Synthetic-only validation and parity tests for the offline browser importer."""
from copy import deepcopy
import json
from math import tau
import subprocess

import pytest

from scripts.continual import ready_path144_audit as check


@pytest.fixture
def records():
    return [check.reader.load(p) for p in check.samples()]


def review(*groups):
    return check.browser([[json.dumps(d) for d in group] for group in groups])


def reject(batches):
    replies = check.browser(batches)
    assert len(replies) == len(batches)
    assert all(list(r) == ["error"] and "secret" not in r["error"] for r in replies)
    assert len({r["error"] for r in replies}) == 1


def test_reference_fixtures_and_no_memory_between_calls(records):
    truth = check.reference(records, check.archive.contents(check.MODEL)[0])
    assert truth == json.loads((check.ROOT/"example-paths.json").read_bytes())
    assert review(records, records) == [truth, truth]
    assert truth["eligible"] == 2 and truth["intervals"] == 111
    assert truth["skipped"] == truth["interrupted"] == 1 and truth["synthetic"]
    assert [len(p["issued"]) for p in truth["paths"]] == [56, 55]
    for p in truth["paths"]:
        assert set(p) == {"sampled", "positions", "issued", "acknowledged"}
        assert p["positions"][0] == [0, 0, 0] and len(p["sampled"]) == len(p["issued"])+1


def test_native_shape_and_metadata_isolation(records):
    # Still entirely synthetic, with the flag removed only for the format test.
    for d in records:
        del d["synthetic"]
        d["start"] = d["exchanges"][0]["start"]-.02
    before, = review(records)
    assert before["eligible"] == 2 and not before["synthetic"]
    for d in records:
        d.update(personal="secret", initial_memory=[123, 456], **{"__proto__": {"secret": 42}})
        d["summary"]["weights"] = "secret"
    after, = review(records)
    assert before == after and "secret" not in json.dumps(after)


def test_atomic_batch_and_session_order(records):
    a, b, _ = records
    native = deepcopy(b)
    native.pop("synthetic")
    native["start"] = native["exchanges"][0]["start"]-.02
    changed = deepcopy(b)
    changed["home"][0] += .01
    for r in changed["exchanges"]:
        r["ref"][0] += .01
        r["issued"][0] += .01
    changed["terminal_feedback"]["ref"][0] += .01
    crossed = deepcopy(b)
    crossed["start"] = a["terminal_feedback"]["sampled"]
    invalid = deepcopy(b)
    invalid["exchanges"][-1]["chosen"] = "secret"
    badstart = deepcopy(native)
    badstart["start"] = badstart["samples"][0]["stamp"]
    groups = [[a, a], [b, a], [a, native], [a, changed], [a, crossed],
              [a, invalid], [a, badstart], [dict(a, synthetic=False)], [dict(a, synthetic=1)]]
    reject([[json.dumps(d) for d in xs] for xs in groups])
    assert review([changed])[0]["eligible"] == 1


def test_lexical_status_and_redaction(records):
    good = json.dumps(records[0])
    duplicate = '{"v\\u0065rsion":3,' + good[1:]
    tokens = ["", "null", '{"secret":', "secret/path/001.json", duplicate, good + "x",
              good.replace('"version": 3', '"version": 3.0'), good.replace('"cycles": 75', '"cycles": 75e0'),
              good.replace('"demo": false', '"demo": true'), good.replace('"version": 3', '"version": NaN'),
              '{"secret": 1e500,' + good[1:], '{"secret":0,"secret":0,' + good[1:],
              '{"deep":' + '['*100 + '0' + ']'*100 + ',' + good[1:]]
    reject([[], None, [True], [records[0]], *[[x] for x in tokens]])


def test_limits_without_saving_large_inputs():
    src = """
    require("./scripts/continual/ready_path144.js");
    const read = i => require("node:fs").readFileSync(
        "artifacts/cl1952_field_receipts/example/00"+i+".json", "utf8");
    const large = read(1).padEnd(33554433);
    const many = Array.from({length: 33}, (_, i) => {
      const d = JSON.parse(read(1));
      d.active = null;
      d.exchanges = [d.exchanges[0]];
      for (const key of ["start", "sampled", "sensed", "chosen", "before_write", "ack"])
        d.exchanges[0][key] += i;
      d.samples = d.marks = d.table_processing = d.onset.wrist = [];
      d.terminal_feedback = null;
      Object.assign(d.summary, {cycles:1, captures:0, detected_release:false});
      return JSON.stringify(d);
    });
    if (readyPath144.review(many.slice(0, 32)).inactive !== 32)
      throw new Error("expected 32 inactive offers");
    for (const group of [[large], many, [1,2,3].map(i => read(i).padEnd(22*1024*1024))]) {
      let blocked = false;
      try { readyPath144.review(group); } catch { blocked = true; }
      if (!blocked) throw new Error("accepted invalid batch");
    }
    """
    subprocess.run(["node", "-e", src], check=True)


def test_miscellaneous_endings(records):
    d = records[0]
    interrupted = deepcopy(d)
    interrupted["summary"]["end"] = "secret/path/timing issue"
    sub = dict(d, substitutions=[dict(sampled=d["exchanges"][24]["sampled"], axes=[2], estimates=[-.4])])
    unpaired = deepcopy(d)
    unpaired.pop("terminal_feedback")
    late = deepcopy(unpaired)
    last = late["exchanges"][-1]
    last.update(ack=last["sampled"]+.1, late=True)
    missing = deepcopy(unpaired)
    missing["exchanges"] = missing["exchanges"][:2]
    missing["summary"].update(cycles=2, captures=0)
    missing.update(samples=[], marks=[], table_processing=[])
    missing["onset"]["wrist"] = []
    inactive = deepcopy(missing)
    inactive["active"] = None
    inactive["summary"]["detected_release"] = False
    cases = [interrupted, sub, unpaired, late, missing, inactive]
    for doc, item in zip(cases, review(*[[x] for x in cases]), strict=True):
        expected = check.reader.parse(doc)
        assert item["paths"] == [] and item["skipped"] == 1
        assert item["offers"][0]["reason"] == expected.reasons[0]
        assert item["interrupted"] == int(not expected.complete)
        assert item["inactive"] == int(doc["active"] is None)
        assert "secret" not in json.dumps(item)


def test_accepted_final_endpoint_only_and_rounding(records):
    d = records[0]
    d["limits"][1] = [-1, 1]
    d["exchanges"][19]["q"][1] = 0.
    for i, n in enumerate((.5, -.5, 1.5, -1.5), 20):
        d["exchanges"][i]["q"][1] = n*tau/4096.
    d["exchanges"][38]["request"][1] = .001  # retained, zero actual displacement
    no_end = deepcopy(d)
    no_end.pop("terminal_feedback")
    for vals in (no_end["samples"], no_end["marks"], no_end["onset"]["wrist"], no_end["table_processing"]):
        vals.pop()
    no_end["summary"].update(captures=len(no_end["samples"]), end="Time limit")
    for candidate, result in zip((d, no_end), review([d], [no_end]), strict=True):
        ref = check.motion.observations(check.reader.parse(candidate))
        assert result["paths"][0] == json.loads(json.dumps(check.asdict(ref)))
        assert [p[0] for p in result["paths"][0]["positions"][1:5]] == [0, 0, 2, -2]
        assert result["intervals"] == (56 if candidate is d else 55)


def test_valid_sensor_events_and_restart(records):
    d = records[0]
    s = d["exchanges"]
    d["wrist_relay"].update(holds=[s[38]["sampled"]], resumed=[s[39]["sampled"]],
                            uses=[[d["active"], d["onset"]["wrist"][18][0]]])
    idle = deepcopy(d)
    for key in ("start", "sampled", "sensed", "chosen", "before_write", "ack"):
        idle["exchanges"][0][key] -= .03
    idle["exchanges"][1]["idle_gap"] = True
    gap = deepcopy(d)
    gap.pop("terminal_feedback")
    gap["samples"][-1]["sampled"] += .055
    prev, row = gap["exchanges"][-2:]
    t = prev["sampled"]
    for key in ("start", "sampled", "sensed", "chosen", "before_write", "ack"):
        row[key] += .055
    row["verified_gap"] = dict(joint=check.reader.JOINTS[1], outcome="verified_outlier", checks=3,
                               ref=row["ref"], output_caps_raw=row["output_caps_raw"],
                               start=t+.025, sampled=t+.064, deadline=t+.074)
    for doc, item in zip((d, idle, gap), review([d], [idle], [gap]), strict=True):
        expected = check.reader.parse(doc)
        assert item["eligible"] == int(expected.eligible)
        assert item["offers"][0]["reason"] == next(iter(expected.reasons), None)


def test_malformed_action_and_sensor_suffixes(records):
    d = records[0]
    bad = []
    for k in ("start", "sampled", "q", "ref", "issued", "request", "wrote", "late",
              "output_caps_raw", "sensed", "chosen", "before_write", "ack"):
        x = deepcopy(d)
        del x["exchanges"][19][k]
        bad.append(x)
    for path, value in [
        (("table_processing", 0, 1), 1e9), (("onset", "wrist", 4, 1), 1.),
        (("marks", 0, 1), [0, 0, -1]), (("marks", 4, 2), [550, 120, 5]),
        (("samples", 0, "point"), [1, 2, 3]), (("exchanges", 38, "output_caps_raw"), [99]*6),
        (("exchanges", 19, "wrote"), 1), (("exchanges", 19, "request"), [True]*5),
        (("exchanges", 19, "issued", 5), .8), (("terminal_feedback", "ref", 0), .1),
        (("terminal_feedback", "ack"), 1), (("summary", "cycles"), 999), (("summary", "demo"), True),
        (("drive",), {"joints": list(reversed(check.reader.JOINTS))}),
        (("wrist_relay", "holds"), [d["exchanges"][19]["sampled"]]),
        (("wrist_relay", "uses"), [[d["active"], 0]]), (("wrist_relay", "bridges"), [1])
    ]:
        x = deepcopy(d)
        obj = x
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] = value
        bad.append(x)
    for doc in bad:
        with pytest.raises(check.reader.InvalidRecord):
            check.reader.parse(doc)
    reject([[json.dumps(d)] for d in bad])
