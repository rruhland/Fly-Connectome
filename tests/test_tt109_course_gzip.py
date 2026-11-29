import gzip
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import zlib

import pytest

from scripts.experimental import tt42_learning_course as course
from scripts.experimental.tt4_transfer_trial import _read, _write
from scripts.experimental.tt109_course_gzip import CourseGzip


def equivalent(actual, reference, value):
    _write(reference, value)
    observed = actual.read_bytes()
    wanted = reference.read_bytes()
    assert gzip.decompress(observed) == gzip.decompress(wanted)
    stream = zlib.decompressobj(31)
    assert stream.decompress(observed) == gzip.decompress(wanted)
    assert stream.eof and stream.unused_data == b"" and stream.unconsumed_tail == b""
    # Python's GzipFile chooses different header OS bytes across versions,
    # but on supported native zlib the deflated stream and footer are exact.
    assert observed[10:] == wanted[10:]
    assert _read(actual) == value


def test_ordered_metadata_and_independent_twins(tmp_path):
    actual, ref, twin = [tmp_path / (name+".json.gz") for name in ("course", "ref", "twin")]
    value = {"start": [7, "ź"], "rows": [], "checkpoint_sha256": "initial", "late meta": {}}
    builder = CourseGzip()
    for i in range(14):
        if i:
            value["rows"].append({"cuts": [{"id": i, "action": [-0.0, 0.8, 1e-5]}], "é": i})
        value["checkpoint_sha256"] = f"snapshot {(i*i):064x}"
        value["late meta"] = {f"stage-{i}": i}
        if i == 3:
            value["note"] = "new post-row field"
        if i == 7:
            value["start"].append(12)  # Altered pre-row bytes rebuild the cache.
        if i == 9:
            value["rows"][0] = {"substitution": True}  # Explicit row replacement rebuilds.
        digest_tail = builder.write(actual, value)
        equivalent(actual, ref, value)
        if i == 12:
            builder.snapshot(twin, digest_tail)
            assert twin.read_bytes() == actual.read_bytes()
    assert len(_read(twin)["rows"]) == 12
    assert len(_read(actual)["rows"]) == 13


def test_resume_from_old_gzip_with_real_native_rows(tmp_path):
    src = Path("artifacts/tt42/learning.json.gz")
    source = _read(src)
    actual, ref, twin = [tmp_path / (name+".json.gz") for name in ("course", "ref", "twin")]
    value = dict(source, rows=source["rows"][:10])
    _write(actual, value)
    builder = CourseGzip()
    value = _read(actual)
    for i in (10, 11, 12):
        value["rows"].append(source["rows"][i])
        value["checkpoint_sha256"] = source["rows"][i]["memory"]["after"]
        closed = builder.write(actual, value)
        equivalent(actual, ref, value)
        if i == 11:
            builder.snapshot(twin, closed)
            assert twin.read_bytes() == actual.read_bytes()
    assert len(_read(twin)["rows"]) == 12


def test_invalid_or_failed_write_keeps_the_old_standalone_file(tmp_path, monkeypatch):
    actual = tmp_path / "course.json.gz"
    value = {"rows": [{"n": 0}], "checkpoint_sha256": "older"}
    builder = CourseGzip()
    builder.write(actual, value)
    original = actual.read_bytes()
    value["rows"].append({"p": float("nan")})
    with pytest.raises(ValueError):
        builder.write(actual, value)
    assert actual.read_bytes() == original
    value["rows"][-1] = {"p": 1.0}

    def interrupt(*args):
        raise OSError("interrupted before replace")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            builder.write(actual, value)
    assert actual.read_bytes() == original
    builder.write(actual, value)
    assert _read(actual) == value


def test_runner_does_not_intercept_nonstandard_callers(tmp_path, monkeypatch):
    ordinary = SimpleNamespace(out=tmp_path / "course.json.gz")
    assert isinstance(course._checkpoint_writer(ordinary), CourseGzip)
    assert course._checkpoint_writer(SimpleNamespace(out=tmp_path / "course.json")) is None
    assert course._checkpoint_writer(SimpleNamespace(out=ordinary.out, legacy_checkpoints=True)) is None
    with monkeypatch.context() as patch:
        patch.setattr(course, "_write", lambda path, data: None)
        assert course._checkpoint_writer(ordinary) is None
    with monkeypatch.context() as patch:
        patch.setattr(course.mpc, "play", lambda *args: None)
        assert course._checkpoint_writer(ordinary) is None


def test_course_resumes_legacy_files_and_keeps_twin_pair(tmp_path, monkeypatch):
    source = _read(Path("artifacts/tt42/learning.json.gz"))
    cards = source["cards"][:13]
    rows = {c["id"]: r for c, r in zip(cards, source["rows"])}
    plan = tmp_path / "plan.json"
    _write(plan, {"practice": cards})
    monkeypatch.setattr(course, "PLAN", plan)
    stop = False

    def play(_arena, _camera, _rig, _stride, _low, _high, _ready, card, _shot, _raw,
             model, _optic, _mode, _cap, _progress):
        if stop and model.serial == 12:
            raise KeyboardInterrupt
        model.serial += 1
        return rows[card["id"]]

    def save(model, path):
        data = str(model.serial).encode()
        path.write_bytes(data)
        return sha256(data).hexdigest()

    def resume(model, path, document):
        data = path.read_bytes()
        assert sha256(data).hexdigest() == document["checkpoint_sha256"]
        model.serial = int(data)
        assert model.serial == len(document["rows"])

    inert = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(course.mpc, "play", play)
    monkeypatch.setattr(course, "_ORDINARY_PLAY", play)
    monkeypatch.setattr(course.mpc, "DeepField", lambda *args: None)
    monkeypatch.setattr(course.mpc, "measured_launches", lambda _: {
        key: row["shot"] for key, row in rows.items()
    })
    monkeypatch.setattr(course.mpc, "centered", lambda _: nullcontext())
    monkeypatch.setattr(course.mpc, "arena", lambda: inert)
    monkeypatch.setattr(course.mpc, "resources", lambda _: (inert, None, None, None, None))
    monkeypatch.setattr(course.mpc, "MPC", lambda *args, **kw: SimpleNamespace(serial=0, close=inert.close))
    monkeypatch.setattr(course, "save", save)
    monkeypatch.setattr(course, "resume", resume)

    args = SimpleNamespace(out=tmp_path / "course.json.gz", n=13, deck="practice",
                           mode="live", feeds=None, carry=None, resume=False, legacy_checkpoints=True)
    stop = True
    with pytest.raises(KeyboardInterrupt):
        course.run(args)
    archived = (tmp_path / "course-12.json.gz").read_bytes()
    assert args.out.read_bytes() == archived
    assert (tmp_path / "course-12.npz").read_bytes() == (tmp_path / "course.npz").read_bytes() == b"12"
    stop = False
    args.resume, args.legacy_checkpoints = True, False
    course.run(args)
    assert len(_read(args.out)["rows"]) == 13
    assert (tmp_path / "course-12.json.gz").read_bytes() == archived
    assert (tmp_path / "course-12.npz").read_bytes() == b"12"
    assert (tmp_path / "course.npz").read_bytes() == b"13"
    equivalent(args.out, tmp_path / "reference.json.gz", _read(args.out))
