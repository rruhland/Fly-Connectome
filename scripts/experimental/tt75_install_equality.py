"""Native composition parity on a preselected genuinely changed positive game."""
import argparse
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch

import numpy as np

from . import tt75_ordinary_play as qualified
from . import tt75_forward_install as adapter
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = qualified.ROOT/'forward-only'
PLAN = ROOT/'install-equality.protocol.json'
OUT = ROOT/'install-equality.json.gz'
INDEX = 2
KEYS = ('actions', 'events', 'score', 'placements', 'searches', 'memory', 'motor_audit', 'field_ticks')


def freeze():
    files = [Path(__file__), Path(adapter.__file__), ROOT/'fresh-stock-screen8.json.gz',
        ROOT/'fresh-dense-screen8.json.gz', ROOT/'fresh-dense.protocol.json',
        qualified.tt80.season.CARRY, qualified.tt80.season.CARRY.with_suffix('').with_suffix('.npz'),
        qualified.tt80.course.mpc.BANK, qualified.tt80.course.OPTIC,
        Path('scripts/experimental/tt75_retina.py'), Path('scripts/experimental/tt75_dense_fit.py'),
        Path('scripts/experimental/tt91_packed_retina.py')]
    plan = dict(schema='tt75_install_native_equality_v1',
        sources={str(p):_hash(p) for p in files}, index=INDEX,
        rule='One fixed screen8 card34/release9060: old1 vs dense3,215 vs392 actual commands. Run the ordinary disabled helper and the enabled scoped helper, preserving passed MPC/Fragments/restorer. Restore the original frozen CARRY and the serial boundary after the two already-paid no-update games. Compare entire canonical actions/events/searches/outcomes/memory and all integer planner fields; only CPU clock differs. Enabled optical source decisions/centers must equal the qualified full-intervention receipt. No new draws, training, fitting, physics or target changes.')
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError('Changed fixed install equality pair')
    _write(PLAN, plan)


def run(feeds):
    plan = _read(PLAN)
    if any(_hash(Path(p)) != h for p, h in plan['sources'].items()):
        raise ValueError('Changed install equality input')
    if OUT.exists():
        raise ValueError('Do not repeat/select equality outcomes')
    mpc, course, season = qualified.tt80.course.mpc, qualified.tt80.course, qualified.tt80.season
    source = {name:_read(ROOT/('fresh-'+name+'-screen8.json.gz')) for name in ('stock','dense')}
    carry = _read(season.CARRY)
    held = {c['id'] for c in _read(ROOT/'fresh-dense.protocol.json')['practice']}
    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    data = dict(schema=plan['schema'], protocol_sha256=_hash(PLAN), rows=[], complete=False,
        actual_control_ticks=0)
    begun, cpu = monotonic(), process_time()
    with qualified.tt80.enabled(), mpc.centered(source['stock']['ready']):
        for mode in ('stock','dense'):
            expected = source[mode]['rows'][INDEX]
            arena = mpc.arena()
            wide, rig, stride, lower, upper = mpc.resources(arena)
            with np.load(mpc.BANK) as bank:
                raw = mpc.DeepField(bank, 'local')
            with patch.object(mpc, 'Fragments',
                lambda path, engine: course.Carried(path, engine, practice=[course.PRACTICE], held=held)):
                model = season.Player(mpc.BANK, raw, coverage=rank, variant='elastic', budget=28)
            try:
                course.resume(model, season.CARRY.with_suffix('').with_suffix('.npz'), carry)
                initial_serial = model.serial
                model.serial += INDEX
                if model.priors.digest() != expected['memory']['before']:
                    raise ValueError('Different supposedly frozen memory')
                with adapter.install(mpc, enabled=mode=='dense'):
                    row = mpc.play(arena, wide, rig, stride, lower, upper,
                        source[mode]['ready'], source[mode]['cards'][INDEX], expected['shot'],
                        raw, model, course.OPTIC, 'frozen', 240, 0)
                data['actual_control_ticks'] += len(row['actions'])
                parity = {key:digest_json(row[key]) == digest_json(expected[key]) for key in KEYS}
                parity['planner_except_cpu'] = digest_json({k:v for k,v in row['planner'].items() if k!='search_cpu_s'}) == digest_json(
                    {k:v for k,v in expected['planner'].items() if k!='search_cpu_s'})
                if mode == 'dense':
                    old, new = expected['forward_observer'], row['forward_optics']
                    parity['all_public_centers'] = digest_json(old['public_points']) == digest_json(new['public_points'])
                    parity['all_forward_sources'] = [d['forward_source']=='upgraded' for d in old['decisions']] == [d['source']=='dense' for d in new['decisions']]
                    parity['all_dense_pv'] = all(np.array_equal(a['belief'], b['dense_pv'])
                        for a,b in zip(old['decisions'],new['decisions'], strict=True) if b['source']=='dense')
                    parity['step_and_memory_objects'] = bool(new['policy_step_unchanged'] and new['memory_object_unchanged'])
                data['rows'].append(dict(mode=mode, row=row, parity=parity, initial_serial=initial_serial,
                    paid_prefix_counter_offset=INDEX, actual_model_serial=model.serial))
                data.update(cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-begun)
                _write(OUT, data)
                print(mode, row['score']['learner'], len(row['actions']), parity, flush=True)
                if not all(parity.values()):
                    raise ValueError('Scoped install changed the qualified ordinary or dense arm')
            finally:
                model.close()
                if wide.renderer._gl_context is not None:wide.renderer._gl_context.make_current()
                wide.close(); arena.close()
    data.update(complete=True, cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-begun)
    _write(OUT, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan','run'))
    parser.add_argument('--feeds', type=Path, default=Path('/tmp/tt25-rallies.json'))
    args = parser.parse_args()
    freeze() if args.mode=='plan' else run(args.feeds)
