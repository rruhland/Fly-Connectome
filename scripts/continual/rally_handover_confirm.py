"""CL1980. Locked ordinary and rival-only predecessor histories."""
from pathlib import Path
import sys

from . import rally_handover_settle as player
from .rally_handover_settle import ROOT, pins, dev

PLAN = ROOT/'CONFIRM.md'
LOCK = 'a006ecf4d251cb39e87f51f963d5f2e17c3915a905d381a88d9ad54e84e4f320'
PANELS = (1102, 1970)


def files():
    assert pins([PLAN])[str(PLAN)] == LOCK
    lock = {}
    for line in PLAN.read_text().splitlines():
        if len(line) >= 67 and line[64:66] == '  ':
            lock[line[66:]] = line[:64]
    assert pins(lock) == lock and len(lock) >= 16
    return player.files() | {PLAN, Path(__file__), *map(Path, lock)}


if __name__ == '__main__':
    sys.setrecursionlimit(7300)
    dev.campaign(PANELS, player.path, files(), player.Turn, player.ROLES)
