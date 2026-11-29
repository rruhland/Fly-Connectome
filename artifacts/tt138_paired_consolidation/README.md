# Can physically paired experience consolidate a local joint correction?

The earlier motor bank produced 234 frozen returns on the separate TT123 releases. After 96 games that became 170, and after 192 more games it became 100, despite acquiring 4,477 more genuinely rewarded fragments. TT138 asks whether the arm can keep the older proposal slate intact unless a local new movement is supported by paired physical outcomes. It does not select or merge whole banks. It does not rely on a next-ball forecast trained on unmatched histories, and does not run a second optimizer after a search fails.

Two archives supply all 96 candidate contrasts. The first 24 compare an early frozen controller to the later memory playing actively. The other 72 compare ordinary TT111 and the regulation-only expanded search from the same TT111 point-120 memory. Each usable pair must have the same measured launch, exact issued command prefix until the first divergence, and identical actual far strike and near bounce for the affected offer. Compare the current and immediately following earned returns. A legal current return without a properly offered next ball is censored. A locally favorable label may reflect an altered outgoing shot that gave the opponent a different ball, not a rescue of the shared incoming offer. [Frozen contrasts, source hashes and stop](protocol.json)

Of 96 pairs, 16 had different proximal outcomes at the first changed matched offer. Nine favored the later variant and seven favored protecting old behavior. One protective example yielded no usable causal camera and action-difference row under the fixed inclusion rule. Replaying 2,054 saved prefix controls reproduced their physical events, then produced 72 causal camera/encoder cue rows, including 25 at actual decision clocks. This took 18.50 CPU seconds. Each cue also stores the actually issued recent relative joint path for proposal testing. The 24 independent TT123 release IDs are held out of all labels and all threshold decisions. [Public cue reconstruction and measured cost](sensors.json) · [Cue and relative motion data](vouchers.npz)

## The signed local rule did not qualify

The gate asks for nearby support from two different favorable releases and no individually closer unfavorable witness. Leave out the entire tested release, including all of its frames. The gate found **one favorable release out of nine**, while qualifying **two unfavorable releases out of six**. It needed at least two favorable releases and no more than half as many unfavorable ones. The hoped-for routing is not supported. No new game was run, no intervention was issued, and there is no physical score estimate for this method. [Leave-release-out results](crossmatch.json)

One common problem was that similar observed incoming contexts had opposed real effects. On 7675 the original return led to another legal return and the newer version did not, yet its nearest favorable neighbor was only 0.707 away in normalized cue coordinates. That neighbor's recorded relative motor path was 0.096 rad RMS away. The favorable query 14993 had a favorable neighbor only 0.697 away and the unfavorable 7675 almost as close at 0.707. More independently issued samples are needed before inferring that overlapping cue states favor the same revision. This mixed proximal-outcome label is also not a direct physical counterfactual for issuing a donor elsewhere.

The literal proposal audit supports the narrower retention claim. The old and newest banks returned the same top prospect on 11 of 25 cached decision cues. A shadow one-slot wrapper preserved the entire older ordered list on all 21 abstentions and the first six slots on all four candidate substitutions. This is code-level parity of queried proposals, not proof of preservation after actual interventions. The support threshold was not changed after qualification failed. [Pre96 and post288 proposal comparison](behavioral-parity.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt138_paired_consolidation seal
python -m scripts.experimental.tt138_paired_consolidation collect
python -m scripts.experimental.tt138_paired_consolidation crossmatch
python -m scripts.experimental.tt138_paired_consolidation parity
python -m pytest -q tests/test_tt138_paired_consolidation.py
```
