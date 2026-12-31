"""CL1971. Same prior test starts with the practice-selected smoother."""
from pathlib import Path
from . import rival_damping_native as pilot

TRANSFER = pilot.ROOT/"TRANSFER.md"
OUT = pilot.ROOT/"transfer.json.gz"

if __name__=="__main__":
    pilot.compare(914,("filter",),OUT,(pilot.PRACTICE,Path(__file__),TRANSFER))
