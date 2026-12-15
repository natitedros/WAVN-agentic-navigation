# Adaptive Agentic Visual Homing: Experimental Plan

*Living document. Last updated: 2026-12-14 (first draft, for the 2026-12-15 meeting). See the change log at the end.
The system being evaluated is described in [system_design.md](system_design.md).*

## 1. Research questions

| | Question |
|---|---|
| **RQ1** | Can an adaptive decision mechanism reach routing accuracy close to always exchanging full images, at a fraction of the communication cost and latency? |
| **RQ2** | Which visual representation (global descriptor, landmark crop, reduced local features, full photo) gives the best matching accuracy per KB exchanged? |
| **RQ3** | When is repositioning (driving to a new viewpoint) worth its cost, and how much does it add to routing success? |
| **RQ4** | Does an LLM that decides the next action itself do better than the cost-aware policy, and is it worth its extra computation? |
| **RQ5** | Do the results hold across environments, and across stronger and weaker perception models? |

**Main hypothesis (H1).** The adaptive policy achieves at least 80% of the always-image baseline's routing
success, with an incorrect routing rate no higher than that baseline's, while exchanging at most 25% of its
data. These targets are set before running and will be reported whether met or not.

## 2. Starting point

Already measured on ModularNeighborhood: 30 cases, 20 solvable and 10 unsolvable. The answer key comes
from depth and camera pose.

| | Text-only | Full image (LightGlue) |
|---|---|---|
| Routing success | 2 / 20 | 9 / 20 |
| Incorrect routes (solvable cases) | 7 / 20 | 0 / 20 |
| False routes (unsolvable cases) | 1 / 10 | 0 / 10 |
| Data per case | 3.3 KB | 277.5 KB |

What these results already tell us:

- **Repositioning (offline, fresh cases):** image-based success rose from 2/23 to 7/23 with no incorrect
  routes, but needed about 11× more image comparisons.
- **Using text as a hard first filter halved image-based success (10 → 5 routes).** Text should therefore
  decide which links to *check first*, not which to rule out.
- **Most measured run time is model inference, not transmission:** 900 s in total vs 19 s with cached model
  outputs. Communication cost only dominates latency on constrained links, so latency is modelled with a
  bandwidth sweep (Section 4).
- **Small sample:** 20 solvable cases is too few. A difference of 1–2 cases is not meaningful, which is one
  reason for the larger evaluation below.

## 3. Methods compared

All methods run on the **same cases** and the **same cached perception outputs** (detections, descriptions,
VLM answers). Differences in results then come from the decisions, not from model randomness.

| ID | Method | Description |
|---|---|---|
| B1 | **Text-only** | Robots exchange text descriptions; clarifying questions on ambiguous matches. (Existing system, best text configuration.) |
| B2 | **Image-based** | Every robot sends its full photo; links come from LightGlue matching. No repositioning. |
| B3 | **Image-based + reposition** | B2, plus every robot tries every reachable viewpoint. Accuracy upper reference; highest cost. |
| B4 | **Fixed rule** | Text ranks the candidates → photos exchanged for the top-k pairs → reposition if a hop is still unresolved → abstain. Same sequence for every case, hand-set thresholds. |
| **P1** | **Adaptive (proposed)** | Cost-aware policy with calibrated probabilities. The LLM language module writes questions and reads answers. Chooses per link among question / descriptor / crop / features / photo / reposition / commit / abstain. |
| P2 | **LLM decider** | Same state, actions and costs as P1, given to an LLM that chooses the action itself. |
| O | **Oracle** (reference) | Uses the answer key to request exactly the evidence needed. Lower bound on cost for each success level; shows how much room is left. |

## 4. Metrics

Correctness is judged by the geometry-based referee. Two boxes are the same object if they show the same
physical surface when projected with depth and pose. A route is correct only if every hop is a real link
and the last robot really sees the target.

| Metric | Definition |
|---|---|
| **Routing success rate** | correct routes / solvable cases |
| **Incorrect routing rate** | incorrect routes / all cases. Reported separately for solvable cases (wrong chain) and unsolvable cases (false route). |
| Abstention rate | "no route" answers / all cases (correct on unsolvable cases, a miss on solvable ones) |
| **Communication overhead** | total bytes exchanged per case, also broken down by message type, plus number of messages |
| **End-to-end latency** | per case: compute time + transmission time + movement time (see below) |
| Movement | metres driven for repositioning per case |
| Link quality | precision and recall of links (diagnostic) |
| Model calls | number of detector / VLM / LLM / matcher calls per case (diagnostic) |

**Latency model.**

```
latency = Σ compute time  +  Σ (bytes / bandwidth + per-message delay)  +  metres / robot speed
```

- **Compute time** is measured per model call on fixed, reported hardware: RTX 2060 6 GB laptop for
  detection and matching, Colab T4 for the VLM and LLM.
- **Bandwidth** is swept over a range covering constrained to normal wireless links (e.g. 1, 5, 20,
  50 Mbps), with a fixed per-message delay.
- **Robot speed** is a stated constant (e.g. 0.5 m/s).

Bandwidth is swept rather than fixed because, as noted in Section 2, the conclusion depends on it.

**Main figures.**
1. Routing success vs. data exchanged (log scale). Baselines appear as points; P1 appears as a curve
   obtained by sweeping its communication price λ_c.
2. Routing success vs. end-to-end latency, one panel per bandwidth.
3. Incorrect routing rate vs. data exchanged.

## 5. Environments and scenarios

**Data source:** TartanGround (photo-realistic simulated environments with depth, pose and multiple
trajectories). The answer key comes from geometry, so no hand labelling is needed. The full pipeline already
exists: build world objects → check trajectories → verify targets → make cases → run.

| Role | Environment | Use |
|---|---|---|
| Development | ModularNeighborhood (current) | Tuning, calibration tables, choosing thresholds |
| Test | 2–3 further TartanGround environments of different types, e.g. one indoor/industrial and one natural or less structured | Results reported here, with no tuning on them |

**Cases per environment:** about 100.

| Group | Share | Meaning |
|---|---|---|
| Solvable now | ~40% | solvable from the robots' current views |
| Solvable after a move | ~40% | needs at least one robot to reposition (≤ 8 m) |
| Unsolvable | ~20% | no true chain exists |

That gives 300–400 cases in total, against 30 now.

**Improvements to the case generator:**
- **Harder unsolvable cases:** robots close to each other and seeing similar scenery, but with no true chain.
  Today's unsolvable cases are too easy because the robots are far apart.
- **Repeated-texture distractors:** the same ground or wall texture used in different places, which causes
  false image matches.
- **Multiple cameras where available:** left, right and back views, so turning can be tested as a cheap
  form of repositioning.

**Statistics.** Methods are compared on the same cases, so paired tests are used:
- McNemar's test for success and for incorrect routes
- 95% bootstrap confidence intervals for all rates and for bytes and latency

## 6. Experiments

| ID | Experiment | Answers | Needs VLM? |
|---|---|---|---|
| **E1** | **Representation study.** For true links and hard false links (from the answer key), measure matching accuracy, bytes and compute time for: text; global descriptor; landmark crop; local features with 128 / 256 / 512 / 1024 keypoints at float32 / float16 / 8-bit; full photo. Output: accuracy-vs-KB curve per representation. This also produces the costs and calibration tables for P1. | RQ2 | no |
| **E2** | **Baselines.** B1–B4 on all environments. | baseline for RQ1 | cached |
| **E3** | **Main comparison.** P1 vs. B1–B4 (and the oracle), with λ_c sweep for trade-off curves. | RQ1, RQ3 | cached |
| **E4** | **LLM decider.** P2 vs. P1: success, incorrect routes, bytes, and the decision's own compute time. | RQ4 | yes (LLM) |
| **E5** | **Ablations of P1.** Remove one part at a time: no repositioning; no abstention (always commit); no calibration (raw scores); no crop/feature levels (photo only); template questions instead of the LLM language module. | which parts matter | cached |
| **E6** | **Sensitivity.** Bandwidth sweep; number of robots per case (4, 6, 10); cost of an incorrect route (C_wrong = 1, 3, 10). | robustness | no |
| **E7** | **Perception backbone.** On one environment, repeat E2/E3 with alternative models (Section 7). Does the adaptive policy help more when perception is weak? | RQ5 | yes |
| **E8** | **Generalisation.** P1 calibrated on the development environment only, evaluated on the test environments; compared with calibrating on each environment, to measure the loss from transfer. | RQ5 | cached |

## 7. Perception models to evaluate (E7)

These models are a variable in the experiments, not the contribution. The aim is one comparison table on a
single environment, with the best affordable models used for the main runs. Hardware limits: RTX 2060 6 GB
(laptop) and a Colab T4 16 GB.

| Role | Current | Candidates | Why |
|---|---|---|---|
| Object detection | Grounding DINO (tiny) | Grounding DINO (base); OWLv2; Florence-2; YOLO-World | Current model mislabels objects and misses landmarks. Florence-2 is small and both detects and describes, which may fit the 6 GB GPU. YOLO-World is fast. |
| Description and Q/A (VLM) | Qwen2.5-VL-3B | Qwen2.5-VL-7B in 4-bit (fits a T4); a newer Qwen-VL generation (e.g. Qwen3-VL) | Current model misses some targets and gives uncalibrated confidences. |
| Global descriptor | none | DINOv2 global feature; NetVLAD / MixVPR (place recognition) | Cheap L2 filter. |
| Local features | SuperPoint + LightGlue | same, reduced and quantized | L3–L5 matching. |
| LLM (language module, P2 decider) | none | small local instruction-tuned LLM; a larger hosted model as an upper reference | Decision quality vs. decision time. |

## 8. Threats to validity and limitations

- **Navigation is simulated.** Routes are planned and judged against the answer key, not driven. Driving with
  ViNT is future work.
- **Repositioning is discrete.** A move picks one of the existing recorded viewpoints within 8 m, not an
  arbitrary pose.
- **Simulation only.** TartanGround is photo-realistic, but results on real robots may differ. The earlier
  small real-photo tests (sports complex) are reported as a sanity check only.
- **Thresholds tuned on the development environment** (e.g. the image-match threshold of 62 points) are kept
  fixed on the test environments.
- **Latency is partly modelled.** Compute is measured; transmission is computed from bytes and an assumed
  bandwidth. The assumptions are stated and swept.
- **Non-deterministic models.** VLM and LLM outputs are cached and reused, so all methods see identical
  perception.

## 9. Timeline (about 8 weeks)

| Week | Work |
|---|---|
| 1 | Clean up the repository (archive code from earlier directions); per-message byte and time logging; latency model |
| 2 | E1 representation study (offline); first model check for E7 |
| 3 | Fixed-rule baseline B4; re-run B1–B3 on the active case set (E2 on the development environment) |
| 4–5 | Calibration tables; cost-aware policy P1 with LLM language module; E3 and E5 on the development environment |
| 6 | Build 2–3 test environments with the existing pipeline; improved unsolvable and texture cases |
| 7 | Full runs E2–E4, E6–E8 on all environments; LLM decider P2 |
| 8 | Analysis, figures, write-up |

## 10. Expected outputs

- Table: all methods × all metrics, per environment, with confidence intervals
- Figures: success vs. KB; success vs. latency per bandwidth; incorrect routes vs. KB
- Representation study: accuracy vs. KB per representation
- Ablation table for P1
- Example decision traces: one case where P1 stops at text, one where it escalates to a crop, one where it
  repositions, and one where it abstains

## Change log

| Date | Change |
|---|---|
| 2026-12-14 | First draft for the meeting of 2026-12-15. |
