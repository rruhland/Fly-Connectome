"""Evaluate two direct policies in one deterministic arena until their first different command."""
from argparse import ArgumentParser
from multiprocessing import Value
from time import perf_counter, process_time

import numpy as np

from . import tt437_terminal_learning as experiment
from . import tt440_direct_runtime as timed
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write

course = experiment.course


def observed(arena, camera, eye, tick):
    joints = arena.joints.copy()
    x = course.MP.observed(eye, tick, camera.capture() if tick % 2 == 0 else None, joints)
    return x, joints


def exchange(arena, command):
    transition = arena.exchange(command, course.MP.FAR_COMMAND)
    at_point = any(e["kind"]=="point" for e in transition[-1]["events"])
    if (transition[2] or transition[3]) and not at_point:
        raise ValueError("Trial ended without a native point")
    return at_point


def receipt(arena, actions):
    assert arena.events[-1]["kind"]=="point"
    score = course.MP.audit(arena.events, opening_side=1)
    return dict(own=score["learner"], far=score["opponent"], ticks=len(actions),
                actions=digest_json(actions), events=digest_json(arena.events),
                placements=digest_json(arena.point_placements()))


def finish(world, actor, eye, tick, ref, first, prefix):
    arena, (camera, _, stride, lo, hi) = world[:2]
    actions = prefix.copy()
    for i in range(tick, arena.max_steps):
        if i == tick:
            cmd = first
        else:
            x,q = observed(arena,camera,eye,i)
            cmd = actor.command(x,q,ref,stride,lo,hi)[0]
        actions.append(cmd.tolist())
        ref = np.clip(ref + cmd*stride,lo,hi)
        if exchange(arena,cmd):
            return receipt(arena,actions)
    raise ValueError("Unfinished point")


def play_pair(world, card, shot, first_actor, second_actor):
    arena, (camera, rig, stride, lo, hi) = world[:2]
    actors = (first_actor,second_actor)
    for actor in actors:
        actor.begin()
    assert np.array_equal(first_actor.home,second_actor.home)
    arena.launch(shot,card=card)
    arena.partner.reset(seed=card["seed"])
    eye = course.MP.Vision(rig,arena.control_dt,raw=True)
    eye.eye = course.MP.LearnedOptics(eye.eye,course.G.COURSE.OPTIC)
    ref = first_actor.home.copy()
    prefix = []
    for tick in range(arena.max_steps):
        x,q = observed(arena,camera,eye,tick)
        commands = [actor.command(x,q,ref,stride,lo,hi)[0] for actor in actors]
        if not np.array_equal(*commands):
            # Both policies have consumed the current observation independently.
            # Clone the shared arena and camera before applying either command.
            snapshot = experiment.local.batch.Snapshot(arena,eye,rig,{})
            left = finish(world,first_actor,eye,tick,ref,commands[0],prefix)
            restored_eye,_ = snapshot.restore(arena,rig)
            right = finish(world,second_actor,restored_eye,tick,ref,commands[1],prefix)
            return (left,right),tick
        prefix.append(commands[0].tolist())
        ref = np.clip(ref+commands[0]*stride,lo,hi)
        if exchange(arena,commands[0]):
            result = receipt(arena,prefix)
            return (result,result),len(prefix)
    raise ValueError("Shared execution ended without a native game point")


def benchmark(core):
    course.world_init([core],Value("i",0))
    world=course.WORLD
    deck=experiment.seal()["validation"]
    weights=_read(experiment.SEED_MAP)["weights"]
    lessons=_read(experiment.ROOT/"model.json")["lessons"]
    records=[_read(experiment.ROOT/f"panel-{role}.json.gz") for role in ("seed","learned")]
    rows=[]
    for j,card in enumerate(deck["assessment"]):
        shot=deck["shots"][str(card["id"])]
        actors=[experiment.Direct(weights,items) for items in ([],lessons)]
        now, cpu=perf_counter(), process_time()
        outputs,saved=play_pair(world,card,shot,*actors)
        elapsed, usage=perf_counter()-now,process_time()-cpu
        for out,series in zip(outputs,records,strict=True):
            old=series[j]
            assert card["id"]==old["id"] and old["point"]
            assert all(out[k]==old[k] for k in ("own","far","ticks"))
            assert all(out[k]==digest_json(old[k]) for k in ("actions","events","placements"))
        rows.append(dict(id=card["id"],roles=outputs,common_ticks=saved,separate_ticks=sum(o["ticks"] for o in outputs),
                         independent_cpu_s=sum(r[j]["cpu_s"] for r in records),shared_cpu_s=usage,shared_wall_s=elapsed))
        _write(timed.ROOT/"shared-games.json",dict(rows=rows))
        print("shared",len(rows),saved,[r["own"] for r in outputs],flush=True)
    total=sum(r["separate_ticks"] for r in rows)
    saved=sum(r["common_ticks"] for r in rows)
    _write(timed.ROOT/"shared-results.json",dict(points=len(rows),two_policy_ticks=total,
        actual_physics_ticks=total-saved,eliminated_ticks=saved,saved_fraction=saved/total,
        independent_cpu_s=sum(r["independent_cpu_s"] for r in rows),shared_cpu_s=sum(r["shared_cpu_s"] for r in rows),
        shared_wall_s=sum(r["shared_wall_s"] for r in rows),unchanged_tapes=len(rows)*2))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--core",type=int,default=3)
    benchmark(parser.parse_args().core)
