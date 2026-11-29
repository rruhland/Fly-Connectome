"""Attribute near-planner CPU on exact ordinary nominal and jitter batches."""

import argparse
import ctypes
import os
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt118_issued_prefix as fork
from .tt120_native_continuation import state_key, REVIEWED, REVIEWED_MUJOCO
from .tt4_transfer_trial import _hash, _read, _write
from .tt40_rollout_bench import assert_bits

ROOT=Path("artifacts/tt196_rollout_cpu")
PLAN, OUTPUT=ROOT/"protocol.json",ROOT/"profile.json"
mpc, physics, school, course, season=fork.mpc,fork.physics,fork.school,fork.course,fork.season
CPP=fork.CPP

KEYS=("model_copy","data_make","data_reset","incoming_step","outgoing_step","clearance","distance","free","native_total",
      "incoming_steps","outgoing_steps","clearance_checks","distance_calls","model_bytes","data_bytes","arena_capacity_bytes",
      "source_arena_used_bytes","maximum_worker_arena_bytes","integration_scalar_count","geoms","guard_pairs")
TIMERS=tuple(k[8:].lower() for k in mujoco.mjtTimer.__members__ if k.startswith("mjTIMER_"))
REPEATS=2


def edit(source, swaps):
    for old,new in swaps:
        if source.count(old)!=1:
            raise ValueError(f"Expected one reviewed source location: {old}")
        source=source.replace(old,new,1)
    return source


def instrument(stock):
    return edit(stock,(
        ('#include <vector>', '''#include <vector>
#include <cstring>
#include <ctime>
static mjtNum cpu196() {
    struct timespec time{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&time);
    return time.tv_sec + 1.e-9*time.tv_nsec;
}
extern "C" int tt196_timer_count() { return mjNTIMER; }'''),
        ('double* traces, double* approaches) {','''double* traces, double* approaches, double* audit, bool stages) {
    const double call_begin=cpu196();
    if (audit) std::fill(audit,audit+21+mjNTIMER,0.);
    const mjfTime before_timer=mjcb_time;
    if (stages && audit) mjcb_time=cpu196;'''),
        ('        // Each worker', '''        std::array<double,21+mjNTIMER> p{};
        const double model_begin=cpu196();
        // Each worker'''),
        ('        const mjModel* model = local ? local : nominal;', '''        const double model_end=cpu196();
        p[0]=model_end-model_begin;
        const mjModel* model = local ? local : nominal;'''),
        ('        mjData* d = mj_makeData(model);', '''        mjData* d = mj_makeData(model);
        p[1]=cpu196()-model_end;
        p[13]=model->nbuffer;
        p[14]=d->nbuffer;
        p[15]=d->narena;
        p[16]=source->parena;
        p[17]=d->maxuse_arena;
        p[18]=mj_stateSize(model,mjSTATE_INTEGRATION);
        p[19]=model->ngeom;
        p[20]=pairs;'''),
        ('            mj_copyData(d, model, source);','''            const double reset_start=cpu196();
            mj_copyData(d, model, source);
            p[2]+=cpu196()-reset_start;
            if (stages) std::memset(d->timer,0,sizeof(d->timer));'''),
        ('                    mj_step(model, d);','''                    const double step_start=cpu196();
                    mj_step(model, d);
                    p[struck ? 4 : 3]+=cpu196()-step_start;
                    ++p[struck ? 10 : 9];'''),
        ('                        const double threshold','''                        const double guard_start=cpu196();
                        ++p[11];
                        const double threshold'''),
        ('                            if (mj_geomDistance(model, d, first_geom, second_geom, horizon, nullptr) < threshold) {','''                            const double distance_start=cpu196();
                            const double dist=mj_geomDistance(model,d,first_geom,second_geom,horizon,nullptr);
                            p[6]+=cpu196()-distance_start; ++p[12];
                            if (dist < threshold) {'''),
        ('                    }\n                    if (fault) break;\n                    const double x','''                        p[5]+=cpu196()-guard_start;
                    }
                    if (fault) break;
                    const double x'''),
        ('        }\n        mj_deleteData(d);\n        if (local) mj_deleteModel(local);\n    }','''            p[17]=std::max(p[17],static_cast<double>(d->maxuse_arena));
            if (stages) for (int k=0;k<mjNTIMER;++k) p[21+k]+=d->timer[k].duration;
        }
        const double free_start=cpu196();
        mj_deleteData(d);
        if (local) mj_deleteModel(local);
        p[7]=cpu196()-free_start;
        #pragma omp critical
        {
            if (audit) {
                for (int k=0;k<13;++k) audit[k]+=p[k];
                for (int k=13;k<21;++k) audit[k]=std::max(audit[k],p[k]);
                for (int k=0;k<mjNTIMER;++k) audit[21+k]+=p[21+k];
            }
        }
    }
    if (stages && audit) mjcb_time=before_timer;
    if (audit) audit[8]=cpu196()-call_begin;'''),
        ('near_count, feedback, traces, nullptr);','near_count, feedback, traces, nullptr, nullptr, false);'),
    ))


def library(folder):
    root=Path(mujoco.__file__).parent
    binary=next(root.glob("libmujoco.so.*"))
    src=Path(folder)/"profile.cpp"; target=src.with_suffix(".so")
    src.write_text(instrument(CPP.read_text()))
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC","-fopenmp",
                    "-I",str(root/"include"),str(src),str(binary),f"-Wl,-rpath,{root}","-o",str(target)],check=True)
    # This isolated process uses the binding's own existing clock by default.
    # Hold the GIL while the detailed variant scopes and restores mjcb_time.
    so=ctypes.PyDLL(str(target)); func=so.trial_strokes_v5
    func.argtypes=(*physics._native_trials()[0].argtypes,ctypes.c_void_p,ctypes.c_bool)
    func.restype=None
    so.tt196_timer_count.restype=ctypes.c_int
    if so.tt196_timer_count()!=len(TIMERS):
        raise ValueError("MuJoCo timing enum changed")
    return func


class Probe:
    def __init__(self,predict,kernel):
        self.predict=predict; self.kernel=kernel
        self.original=predict.trajectories; self.stock=predict.trial
        self.first=None;self.rows=[]

    def __call__(self,goals,target,cutoff,*,feedback=None,traces=None,approaches=None):
        n,h=goals.shape[:2]
        state=state_key(self.predict,target,cutoff)
        if self.first is None:
            self.first=state
        def invoke(method, *, stages=False):
            buf=np.zeros(len(KEYS)+len(TIMERS)); outputs=[None if x is None else x.copy() for x in (feedback,traces,approaches)]
            def call(*args):
                if method=="stock":
                    return self.stock(*args)
                return self.kernel(*args,buf.ctypes.data,stages)
            with patch.object(self.predict,"trial",call):
                start=process_time()
                r,s=self.original(goals,target,cutoff,feedback=outputs[0],traces=outputs[1],approaches=outputs[2])
                elapsed=process_time()-start
            return [a for a in (r,s,*outputs) if a is not None],elapsed,buf,outputs
        actual,_,_, outputs=invoke("stock")
        for want,where in zip(outputs,(feedback,traces,approaches),strict=True):
            if where is not None:
                where[:]=want
        cpu=[]; probe=[]; internal=None
        for j in range(REPEATS):
            order=("stock","plain") if (len(self.rows)+j)%2 else ("plain","stock")
            values={}
            for k in order:
                aux,t,b,_=invoke(k)
                assert_bits(actual,aux)
                values[k]=t
                if k=="plain":
                    probe.append(b[:len(KEYS)].tolist())
            cpu.append(values)
        measured,tail,payload,_=invoke("stage",stages=True)
        assert_bits(actual,measured)
        if state_key(self.predict,target,cutoff)!=state:
            raise ValueError("Native timing mutated the optical initial state")
        internal=dict(zip(TIMERS,payload[len(KEYS):].tolist(),strict=True))
        self.rows.append(dict(kind="nominal" if state==self.first else "jitter", n=n,control_frames=h,
                              short_scope=h==mpc.HORIZON, outputs_present=[x is not None for x in outputs],
                              legal=int(np.isfinite(actual[1][:,0]).sum()), cpu=cpu, clocked=probe,
                              detailed_stage_cpu_s=tail, stages=internal))
        return actual[0],actual[1]


def seal():
    previous=_read(fork.PLAN)
    by_name=("prior-veto","independent-miss","routine")
    cases=[r for kind in by_name for r in [x for x in previous["cases"] if x["roster"]==kind][:2]]
    paths={fork.PLAN,CPP,mpc.BANK,course.OPTIC,course.PRACTICE,season.CARRY,
           season.CARRY.with_suffix("").with_suffix(".npz"),season.fresh.RISK}|{Path(c["source"]) for c in cases}
    doc=dict(cases=cases,keys=KEYS,stage_keys=TIMERS,repeats=REPEATS,
             files={str(p):_hash(p) for p in sorted(paths)},
             rule="Two saved decisions in each established difficulty stratum. Run genuine ordinary short and long native"
                  " batches with the actual nominal and jitter solver state. Exact bits across all native outputs; CPU clock"
                  " on one actual native worker. Separate instrumented MuJoCo stage timers from the main scope. Quantify"
                  " model copy, data creation, per-candidate reset, physics, clearance and cleanup. No altered control or"
                  " physics is used by any candidate search. Prioritize an implementation only if the measured whole-loop"
                  " removable share makes it valuable, not because the reserved arena looks large.")
    import json
    doc=json.loads(json.dumps(doc))
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=doc:
        raise ValueError("Changed frozen source state strata")
    _write(PLAN,doc)


def run():
    plan=_read(PLAN)
    if (mujoco.__version__!=REVIEWED_MUJOCO or _hash(CPP)!=REVIEWED or os.environ.get("OMP_THREAD_LIMIT")!="1"
            or any(_hash(Path(p))!=h for p,h in plan["files"].items())):
        raise ValueError("Require the reviewed MuJoCo build and exact single-native-worker inputs")
    docs={}; carry=_read(season.CARRY); rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with np.load(mpc.BANK) as bank:
        raw=mpc.DeepField(bank,"local")
    d=_read(OUTPUT) if OUTPUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d["protocol"]!=_hash(PLAN):
        raise ValueError("Changed the prescribed measured cases")
    if d["complete"]:
        return
    with school.enabled(),TemporaryDirectory(prefix="tt196-cpu-") as f:
        calls=library(f)
        for case in plan["cases"][len(d["rows"]):]:
            src=case["source"]
            if src not in docs:
                docs[src]=fork.earlier.source(Path(src))
            doc=docs[src]; c,r=doc["cards"][case["i"]],doc["rows"][case["i"]]
            tick,ready=case["tick"],np.asarray(doc["ready"])
            with mpc.centered(ready):
                a=mpc.arena(); cam,rig,*_=mpc.resources(a)
                with patch.object(mpc,"Fragments",lambda b,e:fork.Carried(b,e,practice=[course.PRACTICE],held=set())):
                    actor=season.Player(mpc.BANK,raw,coverage=rank,variant="elastic",budget=28)
                try:
                    course.resume(actor,season.CARRY.with_suffix("").with_suffix(".npz"),carry); actor.begin()
                    eye,x,q,ref,_,encoder,history=school.observed_prefix(a,cam,rig,c,r,tick,a._arm_ids[1][2])
                    if x is None or encoder is None or x[4]>=-.9:
                        raise ValueError("No verified public incoming snapshot")
                    fork.warm(actor,a,raw,ready,rig,history,eye,tick,q,ref,r)
                    drive,conf=raw.get(x,q); base=ready if drive is None else ready+conf*(drive-ready)
                    capture=Probe(actor.engine.predict,calls)
                    with patch.object(actor.engine.predict,"trajectories",capture):
                        actor.search(tick,x,q,ref,base)
                    d["rows"].append(dict(case=case,batches=capture.rows,ordinary_search=actor.notes[-1],bit_exact=True))
                    _write(OUTPUT,d)
                    print(c["id"],"actual calls",len(capture.rows),"candidate rows",sum(b["n"] for b in capture.rows),flush=True)
                finally:
                    actor.close();cam.renderer._gl_context.make_current();cam.close();a.close()
    d["complete"]=True;_write(OUTPUT,d)


def report():
    p=_read(PLAN);d=_read(OUTPUT)
    if not d["complete"] or _hash(PLAN)!=d["protocol"] or not all(r["bit_exact"] for r in d["rows"]):
        raise ValueError("Incomplete exact candidate attribution")
    rows=[b for r in d["rows"] for b in r["batches"]]; out={}
    for k in ("all","nominal","jitter"):
        batch=[b for b in rows if k=="all" or b["kind"]==k]
        durations={name:sum(median(v[i] for v in b["clocked"]) for b in batch) for i,name in enumerate(KEYS[:9])}
        sizes={name:int(max(v[i] for b in batch for v in b["clocked"])) for i,name in enumerate(KEYS) if i>=13}
        raw=sum(median(x["stock"] for x in b["cpu"]) for b in batch)
        counts={name:int(sum(median(v[i] for v in b["clocked"]) for b in batch)) for i,name in enumerate(KEYS[9:13],9)}
        stage={name:sum(b["stages"][name] for b in batch) for name in TIMERS}
        alloc=sum(durations[v] for v in ("model_copy","data_make","data_reset","free")) / raw
        step=(durations["incoming_step"]+durations["outgoing_step"])/durations["native_total"]
        out[k]=dict(batches=len(batch),candidates=sum(b["n"] for b in batch),unmodified_cpu_s=raw,
            categories_cpu_s=durations,steps_and_checks=counts,maximum_sizes=sizes,solver_stage_cpu_s=stage,
            fraction_allocation_and_reset_of_stock_native_cpu=alloc,
            estimated_entire_loop_ceiling_from_allocating_or_copying_nothing=alloc*.446,
            fraction_step_of_instrumented_native_cpu=step,
            estimated_entire_loop_ceiling_from_eliminating_collision_everywhere=step*stage["pos_collision"]/stage["step"]*.446)
    receipt=dict(source=_hash(OUTPUT),protocol=_hash(PLAN),mujoco_version=mujoco.__version__,
        shared_live_near_fraction=.446,near_fraction_reference="artifacts/tt167_body_budget/README.md",groups=out,
        decision="No allocator, simulation or live model change. Sampled removable copying/creation budget is too small.")
    for name in ("islands","islands-full-horizon"):
        islands=ROOT/f"{name}.json"
        if islands.exists():
            audit=_read(islands)
            if audit["protocol"]!=_hash(PLAN):
                raise ValueError("Far diagnostics use a different model")
            receipt[f"{name}_receipt"]=_hash(islands)
    _write(ROOT/"summary.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","run","report"))
    globals()[p.parse_args().stage]()
