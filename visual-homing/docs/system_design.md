# Adaptive Agentic Visual Homing: System Design

*Living document. Last updated: 2026-12-14 (first draft, for the 2026-12-15 meeting). See the change log at the end.*

## 1. Problem

A robot (the **requester**) has to reach a target it cannot see. Other robots in the area each see part of
the scene. If robot A sees a landmark that robot B also sees, and B sees the target, the requester can be
guided along the chain A → B → target. The system has to:

1. find a chain of robots linked by shared landmarks that ends at a robot that sees the target, **or**
2. abstain ("no route") when no reliable chain exists,

while keeping three costs low:
- **communication**: the bytes exchanged between robots and the path-finder agent
- **computation**: model calls and their run time
- **physical effort**: the metres robots drive to look again

### Why an adaptive approach (preliminary findings)

ModularNeighborhood environment (TartanGround), 30 cases: 20 solvable and 10 unsolvable. The answer key
comes from depth and camera pose.

| | Text-only landmark matching | Full-image matching (LightGlue) |
|---|---|---|
| Correct routes | 2 / 20 | 9 / 20 |
| Incorrect routes | 7 / 20 | 0 / 20 |
| False routes on unsolvable cases | 1 / 10 | 0 / 10 |
| Data exchanged per case | 3.3 KB | 277.5 KB |

- **Text is cheap but unreliable.** Look-alike houses, hedges and fences get the same description.
- **Images are reliable but about 80× more expensive.**
- **Repositioning helps.** Letting a robot move (≤ 8 m) and look again raised image-based routes on fresh
  cases from 2/23 to 7/23, with no incorrect routes. However, it multiplied the number of image comparisons
  by about 11.
- **Same-object judgement with a small vision-language model failed.** Asking Qwen2.5-VL-3B whether two
  landmark crops show the same object was unreliable: it often said "no" even when shown the same crop twice.

None of the fixed strategies is good on every measure. The system therefore needs to decide, case by case,
how much evidence to collect and of what kind. That decision mechanism is the research contribution.

## 2. Design principles

1. **Escalate only where uncertain.** Start with the cheapest evidence (text). Request richer evidence only
   for the links that matter for the route and are still uncertain.
2. **Abstaining is a valid outcome.** An incorrect route sends a robot the wrong way, which is worse than
   saying "no route". The cost of an incorrect route is an explicit parameter.
3. **Agents act only through messages.** Agents never call each other directly. The in-process message bus
   can later be replaced by ROS 2 topics without changing agent logic.
4. **Pretrained models only.** Nothing is trained per environment. Only a small calibration step is fitted
   on a development environment (Section 6.4).
5. **Every message is measured.** Each message records its size and timestamp, so communication overhead and
   latency come directly from the logs.

## 3. Architecture

```
                         ┌───────────────────────────────────────────┐
                         │   PATH-FINDER AGENT  (edge / central)     │
                         │                                           │
  homing_request ───────►│  Belief state  (links, target, routes)    │
                         │        │                                  │
                         │        ▼                                  │
                         │  Decision policy (cost-aware)  ◄── costs  │
                         │        │          ▲                       │
                         │        │          │ questions, answers,   │
                         │        │          │ description matching  │
                         │        │     Language module (LLM)        │
                         │        ▼                                  │
                         │  Route planner (most reliable chain)      │
                         └──────┬─────────────────────────▲──────────┘
                    requests    │                         │  reports
         (question, crop, features, photo, move)          │  (text, answers, crops,
                                │                         │   features, photos)
          ┌─────────────────────▼──┐   ┌──────────────────┴─────┐
          │ ROBOT AGENT  A         │   │ ROBOT AGENT  B   ...   │
          │  perception tools:     │   │                        │
          │  detector, VLM,        │   │                        │
          │  feature extractor     │   │                        │
          │  navigator (move)      │   │                        │
          └────────────────────────┘   └────────────────────────┘
```

| Component | Runs on | Role |
|---|---|---|
| **Robot agent** | each robot | Reports what it sees as text. Answers questions. On request, sends a landmark crop, compressed visual features, or its full photo. Moves to a new viewpoint and reports again. |
| **Path-finder agent** | edge device or one designated robot | Keeps the belief state, decides the next action, plans the route, and sends the route or "no route". |
| **Decision policy** | inside the path finder | Chooses the next action by weighing expected gain in routing accuracy against communication, computation and movement cost (Section 6). |
| **Language module (LLM)** | inside the path finder | Handles the parts that need language: writing clarifying questions, interpreting free-text answers, and judging whether two descriptions refer to the same kind of thing. It does **not** choose the action type in the main system. |
| **Route planner** | inside the path finder | Finds the most reliable chain: a shortest path on −log(link confidence), with the target as the final node. |
| **Perception tools** | robots (and path finder for matching) | Object detector, vision-language model, local and global feature extractors (Section 8). These are tools used by agents, not agents themselves. |
| **Navigator** | robots | Drives along the route. Currently simulated; ViNT is planned. |

### Where AI is used, and how

The path finder is an **agent** in the standard sense: it keeps a belief, decides, and acts through messages.
AI is used at three levels:

1. **Decision-making (main system: cost-aware policy).** A transparent rule that picks the action with the
   best expected benefit per unit of cost, using calibrated probabilities. One trade-off parameter moves it
   between "cheap" and "accurate".
2. **Language reasoning (LLM).** Choosing which attribute best separates look-alike candidates ("Is the door
   red or blue?"), turning free-text answers into structured attributes, and matching descriptions that use
   different words for the same thing.
3. **Perception (pretrained vision models).** Detection, description, and visual matching.

An **LLM-only decider** gets the same state and costs and chooses the action itself. It is evaluated as a
comparison condition, to test whether a general-purpose LLM decides better than the cost-aware policy and
whether it is worth its extra computation.

## 4. Information levels

Evidence about a candidate link can be collected at increasing cost. The policy does not have to go through
the levels in order; it can skip levels when a cheaper one is not expected to help.

| Level | What is exchanged | Approx. size | Status |
|---|---|---|---|
| L0 Text report | Object label + attributes (color, material), boxes | ~3.3 KB per case (all robots) | implemented |
| L1 Clarifying Q/A | One question and a short answer about a specific object | < 0.5 KB | implemented |
| L2 Global descriptor | One compact vector per landmark or photo (e.g. 256–1024 values, quantized) | ~0.25–4 KB (to measure) | planned |
| L3 Landmark crop | JPEG of the landmark's bounding box | to measure (expected a few KB to tens of KB) | message exists; matcher planned |
| L4 Local features | Keypoints + descriptors of the landmark region, reduced in number and quantized | to measure | planned |
| L5 Full photo | Whole camera image | ~277.5 KB per case when every robot sends one | implemented |
| L6 Reposition | Robot drives to a nearby viewpoint and reports again at a chosen level | metres + time + that level's bytes | simulated (existing viewpoints ≤ 8 m) |

Note: uncompressed local features can be **larger** than the JPEG photo (2,048 SuperPoint keypoints ×
256 float32 values ≈ 2 MB). L4 is only useful with fewer keypoints, lower precision, and only the
landmark region. Experiment E1 measures this.

## 5. Belief state

The path finder keeps, per homing task:

- **Candidate links**: for each pair of objects seen by two robots:
  - current probability that they are the same physical object
  - the evidence used so far (which levels)
  - features: description similarity, object distinctiveness (how many look-alikes each robot sees),
    surrounding-object overlap, and detector confidence
- **Ambiguity**: for each object, how close the best and second-best candidate matches are.
- **Target hypotheses**: for each robot, the probability that it really sees the target.
- **Route hypotheses**: the most reliable route, its success probability, and the margin over the next-best
  route.
- **Budget used**: bytes exchanged, compute time, metres driven, number of messages.

All probabilities are **calibrated**: raw scores are mapped to probabilities using a development environment
(Section 6.4). This matters because raw model confidences are not trustworthy. In earlier tests, Qwen's
yes/no confidences stayed between 0.5 and 0.8 whether the answer was right or wrong.

## 6. Decision policy

### 6.1 Actions

| Action | Target of the action | Communication | Computation | Movement |
|---|---|---|---|---|
| `ask_question` | one object on one robot | L1 | VLM call on robot, LLM call on path finder | – |
| `request_descriptor` | a link | L2 | feature extraction + vector comparison | – |
| `request_crop` | a link | L3 | matcher on two crops | – |
| `request_local_features` | a link | L4 | keypoint matching | – |
| `request_photo` | a robot pair | L5 | full-image matching | – |
| `reposition` | one robot + viewpoint | L0 + chosen level | perception at the new view | metres |
| `recruit_robot` | a robot not yet asked | L0 | perception on that robot | – |
| `commit_route` | best route | route message | – | – |
| `abstain` | task | "no route" message | – | – |

### 6.2 When does the agent do what? (the professor's first question)

| Decision | When it is taken (initial design) |
|---|---|
| **Request additional information** (question / recruit) | An object has two or more candidate matches with similar probability (ambiguity margin below a threshold), and the LLM can name an attribute that separates them. Or the best route is weak and some robots have not been asked. This is cheap, so it is tried first when it is expected to resolve the tie. |
| **Exchange visual evidence** (descriptor → crop → local features → photo) | A link **on the best route, or one that would change the best route**, has a probability in the uncertain band: not clearly true, not clearly false. The policy picks the cheapest level whose expected confirmation power is enough. Large or background-like landmarks (buildings, hedges, walls), whose crops are not distinctive, go straight to wider context (local features or photo). Links that cannot affect the route are never checked. |
| **Reposition** | Visual evidence is inconclusive **because of the viewpoint**. Examples: some matches but below the confidence needed, a landmark cut off at the image edge, or a robot close to the chain with no usable link. A reachable viewpoint must be expected to improve the link enough to justify the metres driven. |
| **Commit** | The best route's success probability is above the commit threshold (6.3), and no remaining action is worth its cost. |
| **Abstain** | The best route is below the commit threshold, and no remaining action has positive net benefit, or the budget is used up. |

### 6.3 The cost-aware rule

At each step, for each available action *a*:

```
net(a) = V · ΔP(a)  −  λ_c · KB(a)  −  λ_t · seconds(a)  −  λ_m · metres(a)
```

- **ΔP(a)**: expected improvement in the task's value if action *a* is taken. It counts both the higher
  chance of a correct route and the lower chance of an incorrect one. It is estimated from the calibration
  tables: "for a link in this state, this check confirms with probability q and is right with probability r".
- **λ_c, λ_t, λ_m**: prices per KB, per second and per metre. **Sweeping λ_c produces a trade-off curve**
  (routing success vs. communication).

The agent takes the action with the highest positive net value. When no action is positive, it either
commits or abstains:

```
commit if   P(correct) · 1  −  P(incorrect) · C_wrong  >  0     (abstaining scores 0)
```

C_wrong is how many times worse an incorrect route is than abstaining. It sets the commit threshold
directly. For example, C_wrong = 3 means commit only when P(correct) > 0.75.

**How this differs from the fixed-rule baseline:** the fixed rule runs the same sequence for every case
(text → photo for the top candidates → move → give up) with hand-set thresholds. The adaptive policy decides
**per link** whether any check is worth it, which level to use, and when to stop. It also uses calibrated
probabilities instead of hand-set thresholds.

### 6.4 Calibration

On a development environment, record for each kind of evidence (text similarity, crop match, feature match
count, photo match count, VLM answer) how often it is right, binned by its raw score. These tables:

1. turn raw scores into probabilities for the belief state, and
2. give the expected outcome of each action, which ΔP(a) needs.

Calibration is fitted on the development environment only. Other environments are test-only (see the
experimental plan).

### 6.5 Role of the LLM inside the policy

| Task | Input | Output |
|---|---|---|
| Question generation | descriptions of the competing candidates | one short question about the most discriminating attribute |
| Answer interpretation | free-text answer from the robot's VLM | structured attribute(s), or "uncertain" |
| Description matching | two object descriptions | same kind / different kind / unsure (used as a feature, not a final decision) |
| Explanation (logging) | decision trace | one-sentence reason, for analysis and the paper |

## 7. Message protocol

Envelope (unchanged): `message_id, task_id, reply_to, type, sender, receiver, payload`.
New fields on every message: `size_bytes`, `sent_at`, `received_at`.

| Message | Direction | Status |
|---|---|---|
| `homing_request` | requester → path finder | implemented |
| `observation_request` / `observation_report` | path finder ↔ robots (L0) | implemented |
| `clarification_question` / `clarification_answer` | path finder ↔ robot (L1) | implemented |
| `descriptor_request` / `descriptor_report` | path finder ↔ robot (L2) | new |
| `image_request` / `image_report` | path finder ↔ robot (L3 crops) | implemented (crops) |
| `feature_request` / `feature_report` | path finder ↔ robot (L4) | new |
| `photo_request` / `photo_report` | path finder ↔ robot (L5) | implemented |
| `reposition_request` / `reposition_report` | path finder ↔ robot (L6) | new |
| `route_instruction` / `progress_update` | path finder ↔ robots | implemented |
| `no_route_found` (with reason) | path finder → requester (abstain) | implemented; reason to add |

## 8. Perception models

The decision mechanism is model-agnostic: it only needs scores that can be calibrated. The current models
are weak, so a small set of alternatives will be compared as an experimental factor, not as the main
contribution.

| Role | Current | Alternatives to evaluate | Notes |
|---|---|---|---|
| Object detection | Grounding DINO (tiny) | Grounding DINO (base); OWLv2; Florence-2; YOLO-World | Current weaknesses: mislabels (board as "concrete block"), misses landmarks. Florence-2 is small and both detects and describes, so it could run on the 6 GB laptop GPU. |
| Description and Q/A (VLM) | Qwen2.5-VL-3B (Colab T4) | Qwen2.5-VL-7B in 4-bit (fits a T4); a newer Qwen-VL generation (e.g. Qwen3-VL) | Current weaknesses: misses some targets, uncalibrated confidences, cannot judge "same object?" from two joined crops. |
| Local feature matching | SuperPoint + LightGlue | same, with fewer keypoints and quantized descriptors | Used for L3, L4 and L5. |
| Global descriptor | none | DINOv2 global feature; place-recognition descriptors (e.g. NetVLAD, MixVPR) | For L2: a cheap first filter of which pairs to check. DINOv2 was rejected earlier as a "same object?" judge, but this is a different use. |
| Language module / LLM decider | none | a small local instruction-tuned LLM (same family as the VLM); a larger hosted model as an upper reference | Compared on decision quality and decision time. |
| Navigation | simulated | ViNT (pretrained weights available) | Routes are planned, not driven, in the current evaluation. |

## 9. Implementation status

| Part | Status |
|---|---|
| Message bus, robot agents, path finder, route planner | done |
| Text reports, clarifying questions, distinctiveness and context weighting | done |
| Full-photo matching (LightGlue) | done |
| Repositioning cases (scenarios that need a move) | case set done; action not yet inside the agent loop |
| Geometry-based answer key (referee) | done |
| Byte and time logging per message | partial (bytes per case only) |
| Crop / descriptor / local-feature levels | not started |
| Fixed-rule baseline | not started |
| Calibration tables | not started |
| Cost-aware policy | not started |
| LLM language module / LLM decider | not started |
| Repository clean-up (remove code from earlier directions) | planned before the above |

## Change log

| Date | Change |
|---|---|
| 2026-12-14 | First draft for the meeting of 2026-12-15. |
