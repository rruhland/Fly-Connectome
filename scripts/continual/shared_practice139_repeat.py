"""Repeat the unchanged scoring code with nonoverlapping draw seeds."""
from pathlib import Path
from unittest.mock import patch
from . import shared_practice139_screen as screen
from .shared_practice139_screen import ROOT,train

FIRST=55313900
NOTE=ROOT/"REPEAT.md"


def run():
    assert set(range(FIRST,FIRST+screen.BATCH)).isdisjoint(range(train.SEED-1,train.SEED+3000))
    score=screen.challenge
    def checked(name,files):
        files.update({Path(__file__),NOTE})
        return score(name,files)
    with patch.multiple(screen,SEED=FIRST,challenge=checked,
                        SUMMARY=ROOT/"repeat.json",TAPE=ROOT/"repeat.npz"):
        screen.main()


if __name__=="__main__":
    run()
