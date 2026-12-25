import json
import subprocess
from scripts.continual import tilt_remainder_score as trial


def test_correction_is_signed_and_respects_issued_preparation():
    code = """
    const {remainder:r}=require('./scripts/continual/tilt_remainder.cjs');
    const {step}=require('./scripts/continual/execution_memory.cjs');
    const a=[0,-11*step,-11*step,-11*step,0];
    console.log(JSON.stringify([r('residual',33*step,a),r('residual',33*step+2,a),
       r('residual',-33*step-3,a.map(x=>-x)),r('generic_tilt',33*step,a),
       r('generic_tilt',-34*step,a)]));
    """
    assert json.loads(subprocess.check_output(['node','-e',code]))==[0,2,-3,0,-2.5]


def test_rejection_if_all_pairs_on_one_mount():
    data = json.loads((trial.ROOT/'results.json').read_text())
    assert trial.screen(data['contrasts'])==data['checks']
    assert data['contrasts']['carry']['changes']['pair']['net']==2
    assert not data['checks']['pairs'] and not data['passed']
    for k in trial.ALL:
        assert len(data['waits'][k])==4
        assert not any(r['allowed'] or r['wrote'] for r in data['waits'][k])
        assert len(data['groups'][k])==32
        assert data['statistics'][k]['flags']==data['statistics']['carry']['flags']
