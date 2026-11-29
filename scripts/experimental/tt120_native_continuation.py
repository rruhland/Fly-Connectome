"""Opt-in exact continuation for nominal MPC follow-ons on the reviewed native kernel."""

import ctypes
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt29_rally_physics as physics
from . import tt38_joint_mpc as mpc
from . import tt46_continuous_season as season
from .tt4_transfer_trial import _hash
from .tt45_rollout_reuse import compatible

CPP = Path(physics.__file__).with_name("tt29_rally_rollout.cpp")
REVIEWED = "7a9b5b7b259da428d5df40e2b6b91352a403017912ec0073fc69bfe4428db515"
REVIEWED_MUJOCO = "3.17.0"
POOL_SIZE = 64
FLAGS = "bounced landed struck touching_blade table_contact net_crossed fault".split()
SCALARS = "old_y old_z clearance contact_time landing_time land_x land_y best x_best y_best z_best v_best v_after v_before contact_radius".split()


def source(stock):
    definitions = '''
struct PrefixRow {
    int frames = 0;
    std::vector<double> state;
    std::vector<double> rates;
    double feedback[9];
'''
    definitions += "    bool " + ", ".join(FLAGS) + ";\n"
    definitions += "    double " + ", ".join(SCALARS) + ";\n};\n"
    definitions += '''
struct PrefixPool {
    std::vector<PrefixRow> rows;
    explicit PrefixPool(int count):rows(count) {}
};
'''
    init = '''
            int first_frame = 0;
            if (read_slot && read_slot[i] >= 0) {
                const PrefixRow& keep = pool->rows[read_slot[i]];
                first_frame = keep.frames;
'''
    init += "".join(f"                {k} = keep.{k};\n" for k in FLAGS+SCALARS)
    init += '''
                if (!fault) mj_setState(model, d, keep.state.data(), mjSTATE_INTEGRATION);
                std::copy(keep.rates.begin(), keep.rates.end(), rates + i * frames * active_count);
                if (observation) std::copy(keep.feedback, keep.feedback + 9, observation);
            }
            for (int t = first_frame; t < frames && !fault; ++t) {
'''
    remember = '''
            if (write_slot && write_slot[i] >= 0) {
                PrefixRow& keep = pool->rows[write_slot[i]];
                keep.frames = frames;
'''
    remember += "".join(f"                keep.{k} = {k};\n" for k in FLAGS+SCALARS)
    remember += '''
                if (!fault) {
                    keep.state.resize(mj_stateSize(model, mjSTATE_INTEGRATION));
                    mj_getState(model, d, keep.state.data(), mjSTATE_INTEGRATION);
                }
                const double* original_rates = rates + i * frames * active_count;
                keep.rates.assign(original_rates, original_rates + frames * active_count);
                if (observation) std::copy(observation, observation + 9, keep.feedback);
                else std::fill(keep.feedback, keep.feedback + 9, 0.0);
            }
'''
    check = "            if (landed && net_crossed && std::isfinite(best) && clearance >= 0.0) {"
    replacements = (
        ("}  // namespace", definitions+"}  // namespace"),
        ("double* traces, double* approaches) {", "double* traces, double* approaches,\n"
         "    const int* read_slot, const int* write_slot, PrefixPool* pool) {"),
        ("            for (int t = 0; t < frames && !fault; ++t) {", init),
        (check, remember+check),
        ("near_count, feedback, traces, nullptr);", "near_count, feedback, traces, nullptr, nullptr, nullptr, nullptr);"),
    )
    for old, new in replacements:
        if stock.count(old) != 1:
            raise ValueError(f"Cannot safely instrument reviewed source at {old!r}")
        stock = stock.replace(old,new)
    return stock + '''
extern "C" PrefixPool* make_prefix_pool(int n) { return new PrefixPool(n); }
extern "C" void delete_prefix_pool(PrefixPool* p) { delete p; }
extern "C" int count_prefix_data(const PrefixPool* p) {
    return std::count_if(p->rows.begin(),p->rows.end(),[](const PrefixRow& r){return !r.state.empty();});
}
extern "C" size_t bytes_prefix_pool(const PrefixPool* p) {
    size_t n = sizeof(PrefixPool)+sizeof(PrefixRow)*p->rows.capacity();
    for (const PrefixRow& r : p->rows) n += sizeof(double) * (r.state.capacity()+r.rates.capacity());
    return n;
}
'''


@lru_cache(maxsize=1)
def kernel():
    if _hash(CPP) != REVIEWED:
        raise ValueError("Unreviewed native continuation source")
    work = TemporaryDirectory(prefix="tt120-continuation-")
    cpp, binary = Path(work.name)/"continue.cpp", Path(work.name)/"continue.so"
    cpp.write_text(source(CPP.read_text()))
    package = Path(physics.mujoco.__file__).parent
    library = next(package.glob("libmujoco.so.*"))
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-fopenmp",
                    "-I", str(package / "include"), str(cpp), str(library), f"-Wl,-rpath,{package}",
                    "-o", str(binary)], check=True)
    mod = ctypes.CDLL(str(binary))
    ptr = ctypes.c_void_p
    trial = mod.trial_strokes_v5
    trial.argtypes = (*physics._native_trials()[0].argtypes, ptr, ptr, ptr)
    trial.restype = None
    make, release, count, memory = mod.make_prefix_pool, mod.delete_prefix_pool, mod.count_prefix_data, mod.bytes_prefix_pool
    make.argtypes, make.restype = (ctypes.c_int,), ptr
    release.argtypes, release.restype = (ptr,), None
    count.argtypes, count.restype = (ptr,), ctypes.c_int
    memory.argtypes, memory.restype = (ptr,), ctypes.c_size_t
    return trial,make,release,count,memory,work


def supported(rollout):
    model = rollout.model
    return (physics.mujoco.__version__ == REVIEWED_MUJOCO and model.nplugin == 0
            and model.opt.integrator == physics.mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            and rollout.side == 1 and rollout.micro == 8 and len(rollout.axes) == 6)


def state_key(rollout, target, cutoff):
    a = rollout.arena
    m = rollout.model
    mode = physics.mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.zeros(physics.mujoco.mj_stateSize(m, mode))
    physics.mujoco.mj_getState(m, a.data, state, mode)
    return state.tobytes(), target.tobytes(), float(cutoff), a._received_bounce


def exact(a, b):
    return (a is None and b is None) or (a is not None and b is not None
        and np.array_equal(a.view(np.uint64), b.view(np.uint64)))


class ContinueRollout:
    def __init__(self, rollout, *, audit=False):
        self.rollout = rollout
        self.original = rollout.trajectories
        self.trial,self.make,self.release,self.allocated,self.memory,_ = kernel()
        self.pool = self.make(POOL_SIZE)
        self.audit = audit
        self.hits = 0
        self.saved = 0
        self.audited = 0
        self.offset = {}

    def close(self):
        if self.pool:
            self.release(self.pool)
            self.pool=None

    @contextmanager
    def search(self):
        self.offset.clear()
        try:
            with patch.object(self.rollout,"trajectories",self):
                yield
        finally:
            self.offset.clear()

    def __call__(self,goals,target,cutoff,*,feedback=None,traces=None,approaches=None):
        n,h = goals.shape[:2]
        if (not self.pool or feedback is None or approaches is not None
                or goals.dtype != np.float64
                or h not in (mpc.HORIZON, mpc.HORIZON + mpc.TAIL)
                or cutoff != mpc.HORIZON * mpc.DT or not np.array_equal(target, mpc.AIM)
                or (h != mpc.HORIZON and traces is not None)):
            return self.original(goals,target,cutoff,feedback=feedback,traces=traces,approaches=approaches)
        state = state_key(self.rollout,target,cutoff)
        keys = [(state,g[:mpc.HORIZON].tobytes()) for g in goals]
        read = write = None
        actual_hits = 0
        if h == mpc.HORIZON:
            # Never overwrite another worker's slot even if nominal paths
            # repeat in the current/before batch. The first complete row is enough.
            write = np.full(n,-1,np.intc)
            for i,k in enumerate(keys):
                if k not in self.offset and len(self.offset)<POOL_SIZE:
                    write[i] = self.offset[k] = len(self.offset)
                    self.saved += 1
            if not np.any(write >= 0):
                write = None
        elif h > mpc.HORIZON:
            read = np.asarray([self.offset.get(k,-1) for k in keys],dtype=np.intc)
            actual_hits = int(np.sum(read >= 0))
            if not actual_hits:
                read = None
        if read is None and write is None:
            return self.original(goals,target,cutoff,feedback=feedback,traces=traces,approaches=approaches)
        def native(*args):
            self.trial(*args, None if read is None else read.ctypes.data,
                       None if write is None else write.ctypes.data, self.pool)
        expected = None
        if self.audit:
            f = feedback.copy()
            t = None if traces is None else traces.copy()
            expected = (*self.original(goals,target,cutoff,feedback=f,traces=t), f,t)
        with patch.object(self.rollout,"trial",native):
            got = self.original(goals,target,cutoff,feedback=feedback,traces=traces)
        if expected is not None:
            if not all(exact(a,b) for a,b in zip(expected,(*got,feedback,traces))):
                raise ValueError("Continued native row changed a rate, score, feedback or trace bit")
            self.audited += n
        self.hits += actual_hits
        return got


class ContinuePlayer(season.Player):
    """Use the cached continuation only inside the reviewed ordinary search."""
    def __init__(self,*args,continuation=True,audit=False,**kw):
        super().__init__(*args,**kw)
        self.continuation = None
        if (continuation and compatible() and self.variant=="elastic" and _hash(CPP)==REVIEWED
                and supported(self.engine.predict)):
            try:
                self.continuation=ContinueRollout(self.engine.predict,audit=audit)
            except (OSError,subprocess.SubprocessError):
                pass

    def search(self,tick,x,q,reference,base):
        if self.continuation is None:
            return super().search(tick,x,q,reference,base)
        with self.continuation.search():
            return super().search(tick,x,q,reference,base)

    def close(self):
        if self.continuation is not None:
            self.continuation.close()
        super().close()
