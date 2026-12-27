"""CL1863. Keep indices 24--27 on the inherited adapter for no-release holds."""
from pathlib import Path
from unittest.mock import patch
import sys

from . import arc_choice_score as score
from .arc_choice_score import study, ROOT, reader


def main():
    assert all(study.sessions.study.slot(i)==i for i in range(24))
    with patch.object(study.sessions.study, "slot", lambda i:i):
        if sys.argv[1:]==["verify"]:
            score.main()
            reader.write(ROOT/"receipt.json.gz",[Path(__file__),ROOT/"HOLD.md",score.FREEZE,score.RESULT])
        else:
            study.main()


if __name__=="__main__":
    main()
