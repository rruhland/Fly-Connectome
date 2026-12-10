"""Opt-in local snapshots of verified TT516 stock prefixes, never a learner input."""
from argparse import ArgumentParser
import ast
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
import hmac
import io
import os
from pathlib import Path
import pickle
import platform
import secrets
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time
from unittest.mock import patch

import mujoco
import numpy as np
import scipy

from . import tt516_tilt_trials as T
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


PREPARE = T.prepare
ROOT = Path("artifacts/tt524_snapshot_cache")
MAX_BYTES = 64 * 1024**2


def chain():
    """Only the registered TT478/TT463/TT457 context; unfamiliar laws miss closed."""
    fn = T.C.NEAR.local.partner.Native.advance
    maps, logs = [], []
    for module, name, table, log, inner in (
        ("tt478_short_footwork", "enabled.<locals>.move", "attempts", "audit", "prior"),
        ("tt463_reactive_repair", "enabled.<locals>.decide", "attempts", "audit", "earlier"),
        ("tt457_far_net_recovery", "forward_net.<locals>.adapt", "attempted", "audit", None),
    ):
        if fn.__module__ != f"scripts.experimental.{module}" or fn.__qualname__ != name:
            raise ValueError("TT524 requires the exact TT478 opponent context")
        env = {k: v.cell_contents for k, v in zip(fn.__code__.co_freevars, fn.__closure__, strict=True)}
        if env.get("net_only", False):
            raise ValueError("TT524 does not support net-only opponent")
        maps.append(env[table])
        logs.append(env[log])
        if inner:
            fn = env[inner]
    return maps, logs


def validate_draw(w):
    fn = T.M.C.core.draw
    target = T.family_law(w)
    if getattr(fn, "__code__", None) is not target.__code__ or fn.__closure__[0].cell_contents != w["rollin"]:
        raise ValueError("TT524 requires the original TT516 family draw for this row")


def collect_runtime(a, maps, logs):
    values = []
    for table, launch_slot in zip(maps, (1, 1, 2), strict=True):
        if any(key[0] != id(a.partner) or key[launch_slot] != a.launches for key in table):
            raise ValueError("Unexpected opponent context entries outside this physical point")
        values.append({key[3 - launch_slot]: value for key, value in table.items()})
    return values, [list(log) for log in logs]


def install_runtime(a, maps, logs, saved):
    for table, keys, launch_slot in zip(maps, saved[0], (1, 1, 2), strict=True):
        for reception, v in keys.items():
            key = (a.launches, reception) if launch_slot == 1 else (reception, a.launches)
            table[(id(a.partner), *key)] = v
    for log, contents in zip(logs, saved[1], strict=True):
        log.extend(contents)


def isolated(a):
    return (a.partner.flight, a.partner.impact)


def workspace(o):
    d = mujoco.MjData(o.model)
    mujoco.mj_copyData(d, o.model, o.data)
    return d


def player_state(p):
    dynamic = {k: v for k, v in vars(p).items() if k not in ("heads", "tree", "keys", "targets")}
    selected = next((k for k, head in p.heads.items() if head[0] is p.tree), None)
    return dynamic, selected


def install_player(saved):
    p = T.tilt.Player()
    p.__dict__.update(saved[0])
    if saved[1] is not None:
        p.tree, p.keys, p.targets = p.heads[saved[1]]
    return p


def serialize(obj, rig):
    f = io.BytesIO()
    serializer = pickle.Pickler(f, protocol=5)
    serializer.persistent_id = lambda value: "rig" if value is rig else None
    serializer.dump(obj)
    return f.getvalue()


def deserialize(payload, rig):
    def ref(name):
        if name != "rig":
            raise pickle.UnpicklingError("Unknown live reference")
        return rig
    decoder = pickle.Unpickler(io.BytesIO(payload))
    decoder.persistent_load = ref
    return decoder.load()


def model_hash(model):
    data = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=data)
    return sha256(data).hexdigest()


def source_hashes():
    """Over-inclusive static project dependency closure, independent of caller imports."""
    repo = Path.cwd()
    pending = [Path(__file__), Path(T.__file__)]
    hashes = {}
    while pending:
        path = pending.pop().resolve()
        if path in hashes or not path.is_file():
            continue
        content = path.read_bytes()
        hashes[path] = sha256(content).hexdigest()
        if path.suffix != ".py":
            continue
        pending += [path.with_suffix(".cpp"), path.with_suffix(".c")]
        for n in ast.walk(ast.parse(content)):
            if isinstance(n, ast.ImportFrom):
                if n.level:
                    b = path.parent
                    for _ in range(n.level - 1):
                        b = b.parent
                    p = b.joinpath(*(n.module or "").split("."))
                elif n.module and n.module.startswith(("scripts.", "src.")):
                    p = repo.joinpath(*n.module.split("."))
                else:
                    continue
                pending += [p.with_suffix(".py"), p / "__init__.py"]
                pending += [p / (a.name + ".py") for a in n.names]
            elif isinstance(n, ast.Import):
                pending += [repo.joinpath(*a.name.split(".")).with_suffix(".py") for a in n.names
                            if a.name.startswith(("scripts.", "src."))]
    # Runtime-loaded assets/engines are not necessarily visible to the import walk.
    stock = T.tilt.stock
    core = T.M.C.core
    for path in (T.C.CORPUS, T.C.plan.PLAN, T.C.NEAR.source.PLAN, T.C.NEAR.source.G.COURSE.OPTIC,
                 T.MP.BANK, stock.WEIGHTS, stock.base.ROOT / "residual.npz", stock.early.ROOT / "prior.npz",
                 T.tilt.body.actuator.board.MAP, core.ATLAS,
                 *Path(mujoco.__file__).parent.glob("libmujoco.so.*")):
        hashes[path.resolve()] = _hash(path)
    return {str(p.relative_to(repo)) if p.is_relative_to(repo) else p.name: h for p, h in hashes.items()}


def local_directory():
    git = subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], text=True).strip()
    folder = Path(git) / "tt524-snapshots"
    folder.mkdir(mode=0o700, exist_ok=True)
    s = folder.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError("TT524 requires a private local cache owned by the current user")
    return folder


def read_private(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
            raise ValueError("TT524 accepts only privately owned regular files")
        if s.st_size > MAX_BYTES:
            raise ValueError("TT524 snapshot exceeds local size limit")
        return f.read(MAX_BYTES + 1)


def signing_key(folder):
    path = folder / ".key"
    try:
        key = read_private(path)
    except FileNotFoundError:
        # Publish only a complete key so simultaneous spawned workers never see
        # a partially written one. Link does not replace a sibling's valid key.
        with NamedTemporaryFile(dir=folder, prefix=".temporary-") as f:
            f.write(secrets.token_bytes(32))
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(f.name, path, follow_symlinks=False)
            except FileExistsError:
                pass
        key = read_private(path)
    if len(key) != 32:
        raise ValueError("Invalid local TT524 key")
    return key


class Cache:
    """Bind immediately after original TT516 worker initialization, once per worker."""

    def __init__(self):
        self.a, (self.cam, self.rig, *rails) = T.M.WORLD[0]
        if self.a.launches:
            raise ValueError("Bind TT524 before launching anything in the worker")
        self.check_optics()
        self.stock_color = self.a.model.geom_rgba.copy()
        self.stock_force = self.a.model.actuator_forcerange.copy()
        self.models = [model_hash(o.model) for o in (self.a, *isolated(self.a))]
        self.hashes = source_hashes()
        self.signature = digest_json(dict(
            sources=self.hashes,
            models=self.models,
            runtime=[platform.platform(), sys.version, mujoco.__version__, np.__version__, scipy.__version__],
            renderer=[type(self.cam).__module__, type(self.cam).__qualname__, self.cam.hardware,
                      [self.a.width, self.a.height], os.getenv("MUJOCO_GL"), os.getenv("PYOPENGL_PLATFORM")],
            rails=[r.tolist() for r in rails],
            rig=sha256(pickle.dumps(self.rig, protocol=5)).hexdigest(),
        ))
        self.directory = local_directory()
        self.signing_key = signing_key(self.directory)

    def check_models(self):
        model = copy(self.a.model)
        # The only model arrays intentionally changed by launch/step are separately
        # carried by TT516/State. Reject changes to the rest of any native model.
        model.geom_rgba[:] = self.stock_color
        model.actuator_forcerange[:] = self.stock_force
        hashes = [model_hash(model), *(model_hash(o.model) for o in isolated(self.a))]
        if hashes != self.models:
            raise ValueError("TT524 worker model changed after binding")

    def check_optics(self):
        if self.rig.reference or self.rig.registrations or self.rig.checked:
            raise ValueError("TT524 only supports the unregistered TT516 optical rig")

    def identity(self, w, case):
        if (w["key"], w["id"]) != (case["key"], case["id"]):
            raise ValueError("Different case and stock prefix")
        return digest_json([self.signature, w, case["leg"]])

    def verify_cut(self, s, w, case):
        cut = w["receipt"][case["leg"]]["cut"]
        if s["t"] != cut["t"] or any(not np.array_equal(s[k], cut[k]) for k in ("x", "q", "ref")):
            raise ValueError("Restored causal observation does not equal sealed cut")
        if not np.array_equal(self.a.joints, s["q"]):
            raise ValueError("Restored native encoders do not equal sealed cut")
        prev = [e for e in w["events"] if e["time"] <= float(self.a.data.time) + 1.e-9]
        if digest_json(self.a.events) != digest_json(prev):
            raise ValueError("Restored native events do not equal sealed prefix")

    def prepare(self, w, case, *, require_hit=False, refresh=False):
        """Substitute for T.prepare inside fresh family-draw and TT478 contexts."""
        start, wall = process_time(), perf_counter()
        self.check_optics()
        self.check_models()
        validate_draw(w)
        maps, logs = chain()
        if any(maps) or any(logs):
            raise ValueError("TT524 requires a fresh opponent context for each prepare")
        identity = self.identity(w, case)
        path = self.directory / (identity + ".snapshot")
        signed = None
        if not refresh:
            try:
                signed = read_private(path)
            except FileNotFoundError:
                pass
        if signed is not None:
            tag, payload = signed[:32], signed[32:]
            want = hmac.digest(self.signing_key, bytes.fromhex(identity) + payload, "sha256")
            if not hmac.compare_digest(tag, want):
                raise ValueError("TT524 refuses an unauthenticated local cache entry")
            s, actor, workspaces, scoped = deserialize(payload, self.rig)
            s["plant"].dynamic["launches"] = self.a.launches + 1
            s["player"] = install_player(actor)
            s["plant"].restore(self.a)
            self.a.model.geom_rgba[:] = s["color"]
            for o, data in zip(isolated(self.a), workspaces, strict=True):
                mujoco.mj_copyData(o.data, o.model, data)
            install_runtime(self.a, maps, logs, scoped)
            self.verify_cut(s, w, case)
            s["prefix_cpu_s"] = process_time() - start
        elif require_hit:
            raise FileNotFoundError(f"No matching verified TT524 snapshot for {case['key']}/{case['leg']}")
        else:
            s = PREPARE(w, case)
            self.check_optics()
            payload = serialize(({k: v for k, v in s.items() if k != "player"}, player_state(s["player"]),
                                 [workspace(o) for o in isolated(self.a)], collect_runtime(self.a, maps, logs)), self.rig)
            if len(payload) + 32 > MAX_BYTES:
                raise ValueError("TT524 snapshot exceeds local size limit")
            tag = hmac.digest(self.signing_key, bytes.fromhex(identity) + payload, "sha256")
            with NamedTemporaryFile(dir=self.directory, prefix=".temporary-", delete=False) as f:
                tmp = Path(f.name)
                try:
                    f.write(tag)
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        s["tt524"] = dict(hit=signed is not None, identity=identity, bytes=path.stat().st_size,
                          cpu_s=process_time() - start, wall_s=perf_counter() - wall)
        return s

    @contextmanager
    def enabled(self):
        """An outer, scoped opt-in. TT516 and its pinned callers remain unedited."""
        with patch.object(T, "prepare", self.prepare):
            yield self


def digests(r):
    keys = ("public", "events", "placements", "moves", "outgoing", "native_geometry_audit_only",
            "incoming", "expected", "target", "next_own", "target_contact", "touched", "censor")
    return {k: digest_json(r[k]) for k in keys}


def no_clock(x):
    if isinstance(x, dict):
        return {k: no_clock(v) for k, v in x.items() if k not in ("cpu_s", "wall_s")}
    if isinstance(x, (list, tuple)):
        return [no_clock(v) for v in x]
    return x


def benchmark(mode, index, core, prior_index=None):
    os.sched_setaffinity(0, {core})
    start, wall = process_time(), perf_counter()
    T.C.worker((core,))
    cache = Cache()
    init = dict(cpu_s=process_time() - start, wall_s=perf_counter() - wall, sources=len(cache.hashes))
    cases = T.seal()["cases"]
    corpus = {w["key"]: w for w in _read(T.C.CORPUS)["rows"]}
    C = cases[index]
    W = corpus[C["key"]]
    archive = _read(T.get_case(C))
    if prior_index is not None:
        prior, previous = cases[prior_index], _read(ROOT / f"{prior_index}-write.json")
        other = corpus[prior["key"]]
        dose = next(r["physics"]["amount"] for r in previous["branches"] if r["physics"]["actual_powered"])
        with patch.object(T.M.C.core, "draw", T.family_law(other)), T.C.NEAR.local.partner.enabled([]):
            ready = cache.prepare(other, prior, require_hit=True)
            known = T.branch(other, prior, ready, dose)
            if digests(known) != next(r["physics"]["hashes"] for r in previous["branches"]
                                      if r["physics"]["amount"] == dose):
                raise ValueError("Warm-worker primer changed its native suffix")
    resident_launches = cache.a.launches
    log = []
    with patch.object(T.M.C.core, "draw", T.family_law(W)), T.C.NEAR.local.partner.enabled(log):
        S = cache.prepare(W, C, require_hit=mode == "read", refresh=mode == "write")
        if cache.a.launches != resident_launches + 1:
            raise ValueError("Cached native branch did not preserve worker launch sequence")
        print(f"TT524 {mode} restored cut {S['t']}: {S['tt524']}", flush=True)
        r = []
        if mode == "read":
            expected = _read(ROOT / f"{index}-write.json")
            if expected["setup"]["identity"] != S["tt524"]["identity"]:
                raise ValueError("Different independently prepared snapshot")
        for i, amount in enumerate(C["doses"]):
            before = len(log)
            B = T.branch(W, C, S, amount)
            exact = digests(B)
            old = next(b for b in archive["branches"] if b["amount"] == amount)
            if exact != digests(old):
                raise ValueError(f"Changed archived physical branch {amount}: "
                                 f"{[k for k in exact if exact[k] != digests(old)[k]]}")
            a = cache.a
            physics = dict(amount=amount, hashes=exact, far_requests=digest_json(no_clock(a.partner.requests)),
                           far_reports=digest_json(no_clock(a.partner.reports)),
                           far_recovery_events=digest_json(no_clock(log[before:])),
                           far_recoveries=len(log)-before, control_clocks=len(B["public"]),
                           native_substeps=len(B["native_geometry_audit_only"]),
                           changed_commands=sum(any(v for v in move["actually_issued_delta"]) for move in B["moves"]),
                           actual_legal=bool(B["target"] and B["target"]["legal"]),
                           actual_powered=bool(B["target"] and B["target"]["powered"]))
            if mode == "read" and physics != expected["branches"][i]["physics"]:
                raise ValueError(f"Independent cached suffix mismatch {amount}: "
                                 f"{[k for k in physics if physics[k] != expected['branches'][i]['physics'][k]]}")
            r.append(dict(physics=physics, cpu_s=B["cpu_s"], wall_s=B["wall_s"]))
            print(f"TT524 {mode} {amount:+.3f}: exact {physics['control_clocks']} clocks, "
                  f"{physics['changed_commands']} changed, paid={physics['actual_legal']}, "
                  f"powered={physics['actual_powered']}", flush=True)
    if not any(b["physics"]["changed_commands"] and b["physics"]["actual_powered"] for b in r):
        raise ValueError("Include a real nonzero acted and powered suffix in this proof")
    ROOT.mkdir(parents=True, exist_ok=True)
    file = f"{index}-{mode}" + (f"-after-{prior_index}" if prior_index is not None else "")
    _write(ROOT / f"{file}.json", dict(mode=mode, pid=os.getpid(), init=init, case=C, t=S["t"],
           original_prefix_cpu_s=S["prefix_cpu_s"], setup=S["tt524"], branches=r,
           prior_index=prior_index, resident_launches=resident_launches,
           archive_sha256=_hash(T.get_case(C)), cached_physics_exact=mode == "read"))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["read", "write"])
    p.add_argument("--index", type=int, default=10)
    p.add_argument("--core", type=int, default=2)
    p.add_argument("--prior-index", type=int)
    args = p.parse_args()
    benchmark(args.mode, args.index, args.core, args.prior_index)
