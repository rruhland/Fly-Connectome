"""Run the pinned TT1241 trial with its corrected, JSON-safe report writer."""
from unittest.mock import patch

from . import tt1241_early_center as trial, tt1241_report as report


def run():
    original=trial._write
    def write(path,record):
        if path==trial.ROOT/'summary.json':
            report.run()
        else:
            original(path,record)
    with patch.object(trial,'_write',write):
        trial.run()


if __name__=='__main__':
    run()
