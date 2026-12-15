"""CL227. Reissue CL225 online games and take pre-intervention native cuts."""
from pathlib import Path
from unittest.mock import patch
from . import low_capture as capture,arrival_motor as motor

ROOT = Path('artifacts/cl227_successors')


def games(files):
    files.add(Path(__file__))
    yield from capture.cue.entries(motor.ROOT.name,'online',files)


def run(slot,core):
    with patch.multiple(capture,ROOT=ROOT,games=games):
        capture.run(slot,core)


if __name__=='__main__':
    with patch.object(capture.cap,'ROOT',ROOT):
        capture.cap.batch(run,'cuts')
