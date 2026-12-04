"""Zero-game save/reset and own-output observer timing audit."""
from pathlib import Path
from time import process_time
import hashlib

import numpy as np

from . import tt499_predictive_fit as fit
from . import tt499_predictive_state as actor
from .tt487_teacher_residual import Observation
from .tt4_transfer_trial import _hash, _read, _write


def main():
    plan = fit.check()
    geom = _read(actor.ROOT/'static-geometry.json')
    stride, lo, hi = (np.asarray(geom[k]) for k in ('stride', 'low', 'high'))
    tape = _read(Path(plan['teacher_files'][fit.FOLDS[-1][0]]))['record']['public_demonstration'][:1000]
    results = []
    cpu = process_time()
    for mode in fit.MODES:
        path = actor.ROOT/f'fold-3-{mode}.npz'
        player, identical = actor.Player(path), actor.Player(path)
        independent = Observation()
        actions, states = [], []
        prior_actual = np.zeros(5)
        own_differs_from_archived = 0
        maximum_state_error = 0.
        previous_control_influence = 0.
        for row in tape:
            x = None if row['x'] is None else np.asarray(row['x'])
            q, ref = np.asarray(row['q']), np.asarray(row['ref'])
            base = independent.base(x, q)
            key = independent.key(x, q, ref, base)
            o = player.model['observer']
            phi = player.observation_feature.apply(key)[0]
            before, previous = player.state.copy(), player.previous_u.copy()
            expected = before@o['A']+phi@o['B']+previous@o['C']
            if np.max(abs(previous-prior_actual)) > 1.e-8:
                own_differs_from_archived += 1
                previous_control_influence = max(previous_control_influence,
                    float(np.max(abs((previous-prior_actual)@o['C']))))
            issued = player.command(x, q, ref, stride, lo, hi)
            duplicate = identical.command(x, q, ref, stride, lo, hi)
            if not np.array_equal(issued, duplicate):raise ValueError('Reloaded command diverged')
            if not np.array_equal(player.state, identical.state):raise ValueError('Reloaded state diverged')
            if not np.array_equal(player.previous_u, issued[:5]):raise ValueError('Unissued command fed back')
            maximum_state_error = max(maximum_state_error, float(np.max(abs(player.state-expected))))
            actions.append(issued.copy());states.append(player.state.copy())
            prior_actual = np.asarray(row['u'])[:5]
        if maximum_state_error > 1.e-12:raise ValueError('Observer temporal alignment failed')
        if not own_differs_from_archived or previous_control_influence < 1.e-8:
            raise ValueError('Audit never distinguished own from archived previous commands')
        player.reset()
        for row, expected in zip(tape[:128], actions[:128], strict=True):
            x = None if row['x'] is None else np.asarray(row['x'])
            issued = player.command(x, np.asarray(row['q']), np.asarray(row['ref']), stride, lo, hi)
            if not np.array_equal(issued, expected):raise ValueError('Reset did not clear recurrent history')
        results.append(dict(mode=mode, checkpoint_sha256=_hash(path), controls=len(tape),
            save_load_commands_and_states_bitwise=True, reset_prefix_bitwise=True,
            previous_feedback_is_own_clipped_pupil_output=True,
            own_previous_differs_from_archived_teacher=own_differs_from_archived,
            maximum_control_context_effect=previous_control_influence,
            maximum_independently_reconstructed_state_error=maximum_state_error,
            action_sha256=hashlib.sha256(np.asarray(actions).tobytes()).hexdigest(),
            state_sha256=hashlib.sha256(np.asarray(states).tobytes()).hexdigest()))
    _write(actor.ROOT/'state-audit.json', dict(rows=results, actual_new_game_controls=0,
        archived_teacher_sensor_stream=True, own_computed_previous_control_feedback=True,
        no_teacher_constructed=True, cpu_s=process_time()-cpu))


if __name__ == '__main__':main()
