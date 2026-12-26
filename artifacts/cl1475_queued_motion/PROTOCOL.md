# CL1475 · Are the writes in flight enough to restore a delayed stroke?

Preregistered before fitting or testing at 13faf88e57a07b5e6b217a978c9d8838bb849f75. Use a single CPU for at most 100 CPU seconds. Development only. No camera delay, optical revisions, new starts, hardware, earlier activation or live changes.

Use all 93 CL510 historical cue cuts across 24 launches, ordered by game and leg. Run native CL544 feedback forks with the CL908 integrated readout from its initial public forecast only. Check identical proposed controls and nominal grades against CL908 and independently reissue applied actions. Existing motion limits apply. Each cue begins with an empty movement history and two pending holds. At 60 Hz a request now lands two intervals later. Receipt includes current encoders and applied references. No hidden state or future packets in the controller. Limit changed-condition stress to the first cue per launch at three intervals. If CPU is tight, stop after complete paired cases in chronological order, retaining missing counts.

Use CL651 carry public measurements to fit five separate one-step ridge responses in stride units. Regress encoder displacement on initial following error, previous measured displacement and applied reference increment. Compare a carried online arm with frozen, rotating the prior across joints, generic online and online ignoring the movement before landing. Carry only completed transition evidence through that arm's exposures. No updates across unrelated cue boundaries. Reset memory for the stress history. At each exchange, propagate measured state through the known pending writes, and compare to the same model driven at the undelayed reference clock. Add half that displacement residual, capped at .12 stride, to the desired reference at landing. Fade before the deadline. Issue a single bounded rate. No action search, backpropagation or teacher.

Include undelayed CL908, the unchanged movement with FIFO, direct catch-up to the current undelayed reference at landing without feedback, and shortening only the decoder's clock by the FIFO length. On the changed condition use FIFO, catch-up, clock, online and generic online. Count legal returns, contacts, wins gained and displaced, first cues, first six launches and paired gain removing the best launch. Compare commanded and measured travel, abrupt reversals and jerk/speed over shared exposure, plus predicted vs measured movement before the candidate lands. Prefer the simplest timing change if it restores legal returns. Advance the learned residual only for a gain over both timing controls after removing its strongest launch, no decrease on changed delay, and no increased measured jerk/speed against the better timing control. Require a separate positive effect over frozen and generic online for learning claims. No tuning to the results. These isolated interventions cannot establish recovery, complete-game performance or transfer to bouncing.

## SHA-256 pins

```
61c61e9b86c4c877102e928bb9f874f16035fa1521f162e3395e91d5b680407b  artifacts/cl651_fresh_motion/carry/live-3.json.gz
44d04cd767306627bdddd584390040b334fae52d6263507823a4cc14d4c29d29  artifacts/cl486_live_revision/online/live-0.json.gz
0dc11e5deee02ff7c7792c04413bd08a136ff33dd9186144411dc7623c440ebf  artifacts/cl486_live_revision/online/replay-0.json
410e2603ef82a584d5685d5811da695fdb1f4f6f2354c60e833c76bd1e07cd64  artifacts/cl510_rolling_cuts/cuts-0.npz
483f18ad47ab17b1016f931df0cd38b53d36c18644ede5bfbfbbc0c760619e4f  artifacts/cl510_rolling_cuts/cuts-1.npz
aa59212e044bcaacfea651922438b8cdf4608ee46e35e38c0f219705bf92f40d  artifacts/cl510_rolling_cuts/cuts-2.npz
904b98e6222e33fbd2075bb99e428230a55bcabe75037b43e8127025b44ff7dc  artifacts/cl510_rolling_cuts/cuts-3.npz
d7d07fd5f90007db11025a07c471547400e913d88c8a358d1ac9725b139ecf46  artifacts/cl908_intercept_memory/train-0.npz
379cf7d1e79554e100563a35130b97a6e92945c8ac5b708ae30244bdbdf46722  artifacts/cl908_intercept_memory/train-1.npz
7a25495230aba9067e20681716ec2e41a6d733feb4d55044ccbb49be1e263caf  artifacts/cl908_intercept_memory/train-2.npz
e13427856057aa5a093b63f1f970c52aa926a2c7ec704fc08ae750ab3545c3d4  artifacts/cl908_intercept_memory/train-3.npz
2659b79afb5b7b8b4a6bc87a45e698b6d5076a002dcac95d8a6afc8096cb942b  artifacts/cl908_intercept_memory/case-0.json.gz
2a9c8f205af5fcee1b5e442bf1c2bcbc603f75359ad2bf279dd2311af098eecb  artifacts/cl908_intercept_memory/case-1.json.gz
6c128941ebe4e31d4c070153312ccdf15d9e371e75fd7443eebd63059f895413  artifacts/cl908_intercept_memory/case-2.json.gz
7f048efc0a05b4f6880d5d4ae271395fde7488a2f4db69719ec0fa8d9c7142a7  artifacts/cl908_intercept_memory/case-3.json.gz
d7d67bdd1e6a710873bf8648305c45b4d8950fd22188da0de5996178777aec8a  scripts/continual/feedback_forks.py
7d454f2ac0760fa37f1f81254aee3a1d6e69f070967948d55f45b5e4ffd9cf78  scripts/continual/intercept_memory.py
d4fb5717a69ca08457f92898210322b31e3cdf20c24b654eef4bb2769bd0ee0c  scripts/continual/intercept_memory_trials.py
efb52ac695a0193de9bd4fd884e70c029b959be0068e228bd73d47bc11e58e1d  scripts/continual/rolling_cuts.py
```
