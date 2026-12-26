"""CL1119. Rebuild optical positions from archived detections and verify every control."""
from pathlib import Path
from . import drift_memory_score as replay, return_spot_score as camera, spot_control as run


if __name__=='__main__':
    extra = (Path(__file__),Path(camera.__file__),Path(camera.spot.__file__),Path(camera.lens.__file__))
    replay.main(run,camera.simulate,extra)
