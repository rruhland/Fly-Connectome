# CL510 · Rebuild the rolling player's rallies

[Plan](PROTOCOL.md) · [Capture and verification](../../scripts/continual/rolling_cuts.py) · [Evidence](results.json)

We independently replayed all 24 complete [CL486 development games](../cl486_live_revision/README.md) in native physics. The witness saved two simulator states per decision, at the original cue and eight control cycles earlier. The saved encoder readings and joint references agree with recorded public inputs. We rebuilt the 93 command sequences from camera history and the original learned player and compared every issued movement up to recovery, termination or the sequence end. All seven short histories invoked a revision. The games had 69 legal arm returns and 24 terminal arm faults. No acquisitions or new streaks here.

The compressed arrays are for an offline teacher and evaluator. They include simulation truth. No deployment path reads them. The early states can include the opponent's preceding action. [CL511](../cl511_rolling_teacher/README.md) restricts early access to incoming shots. The original and early states describe the same opportunity and must stay together in any split. CL488 remains reserved.

Use the CL486 environment with one BLAS thread and the repository root and src on PYTHONPATH. Run `python -m scripts.continual.native_batch rolling_cuts 0 1 2 3` then `python -m scripts.continual.rolling_cuts`. Primary, 170.14 worker CPU seconds in 75.96 seconds elapsed.
