"""Does the qualified opponent reproduce the 112-return teacher demonstration?"""
from pathlib import Path
from unittest.mock import patch

from . import tt476_reissue as replay
from . import tt481_baseline_streaks as study
from .tt4_transfer_trial import _hash, _read, _write


def main():
    source = replay.SOURCE / "teacher" / "009.json.gz"
    summary = study.panel.ROOT / "qualification-results.json"
    native = study.panel.ROOT / "qualification-native-audit.json"
    qualification = _read(summary)
    if not qualification["enough_and_observed_rate"] or not qualification["variation_retained"]:
        raise ValueError("This opponent has not qualified on reliability and variation")
    metadata = dict(source_sha256=_hash(source), qualification_sha256=_hash(summary),
                    qualification_audit_sha256=_hash(native), opponent_sha256=_hash(Path(study.panel.partner.__file__)))
    with patch.object(replay, "opponent", study.panel.partner):
        try:
            result = replay.verify(source)
        except ValueError as error:
            if "Recorded commands continue beyond the native point" not in str(error) and "Exact native reissue changed" not in str(error):
                raise
            metadata.update(exact=False, reason=str(error))
        else:
            metadata.update(exact=True, result=result)
    _write(study.ROOT / "qualified-teacher-112.json", metadata)


if __name__=="__main__":
    main()
