"""Grade archived calibration, actuator authority and factual body attainment."""
from time import process_time

import numpy as np

from . import tt504_calibration as study
from . import tt504_common_tail as effects
from .tt4_transfer_trial import _read, _write, _hash


def main():
    cpu = process_time()
    study.check()
    root = study.ROOT
    d = _read(root/'calibration.json')
    plan = _read(study.PLAN)
    command_parity = []
    for case in plan['cards']:
        native = _read(root/f"native-{case['card']['id']}.json.gz")
        old = _read(__import__('pathlib').Path(case['source']))
        exact = np.asarray(native['actions'], dtype=np.float64).tobytes() == np.asarray(old['commands'], dtype=np.float64).tobytes()
        command_parity.append(dict(id=case['card']['id'], float64_command_bytes_equal=exact))
        if not exact:raise ValueError('Command values matched but their bytes differed')
    rows = []
    for r in d['sites']:
        n = _read(root/f"native-{r['id']}.json.gz")
        actual = np.asarray(n['public'][r['tick']+effects.PREFIX]['q'])
        nominal = np.asarray(r['attained_q_after_prefix'])
        rates = np.asarray(r['prefix_native_rates'])
        row = dict(id=r['id'], tick=r['tick'], nominal_baseline_legal=r['nominal_legal'][0],
            actual_stock_legal=r['actual_stock_legal'],
            native_distinct_first=effects.count_distinct(rates[:, 0], 1.e-10),
            native_distinct_prefix=effects.count_distinct(rates.reshape(len(rates), -1), 1.e-10),
            planned_native_rate_max_error=float(np.max(abs(rates-np.asarray(r['prefix_issued'])))))
        if 0 not in r['prefix_censored_candidates']:
            error = nominal[0]-actual
            row.update(factual_q3_error=error.tolist(),
                max_factual_q3_error_rad=float(np.max(abs(error[:5]))))
        rows.append(row)
    _write(root/'attainment-audit.json', dict(rows=rows, nominal_vs_measured_trajectory=True,
        no_new_native_actions=True))
    failed = _read(root/'failed-attempt.json')
    _write(root/'closing-decision.json', dict(calibration_sha256=_hash(root/'calibration.json'),
        nominal_label_gate_pass=d['pass_all'], collection_cancelled=True,
        additional_ordinal_probe_run=False, fitted_learners=0, independent_new_game_assessments=0,
        same_data_winner_vs_rich_comparison='Cancelled before fitting: factual common-tail labels fail the fixed recognition gate.',
        actual_controlled_positive_control_steps=sum(c['actual']['ticks'] for c in d['controls']),
        actual_positive_control_legal=sum(c['actual']['legal'] for c in d['controls']),
        actual_positive_control_powered=sum(c['actual']['powered'] for c in d['controls']),
        actual_pupil_gain_claim=False, calibration_only_cpu_s=d['cpu_s'], calibration_only_wall_s=d['wall_s'],
        original_command_byte_parity=command_parity,
        unpreserved_failed_attempt=failed,
        total_actual_control_steps_lower_bound=sum(c['actual']['ticks'] for c in d['controls'])+failed['actual_native_controls_at_least'],
        complete_total_cpu_unknown_due_to_failed_attempt=True, archive_report_cpu_s=process_time()-cpu))


if __name__ == '__main__':main()
