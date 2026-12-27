"""CL1925. Bind the reissuer's independently imported rate readout to CL1924."""
from pathlib import Path
from unittest.mock import patch

from . import switch_evidence as study

if __name__=="__main__":
    with (study.active(),patch.object(study.audit,"distill",study.test.distill),
          patch.object(study.test,"inputs",lambda:[*study.inputs(),Path(__file__)])):
        study.audit.main()
