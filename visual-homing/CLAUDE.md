# WAVN agentic visual homing: project notes for Claude

## What this project is
Multi-robot visual homing with AI agents, extending the DYSWIS / Federated Visual Homing work.
A robot that cannot see its target asks for help. Other robots report what they see, and a shared
path-finder agent builds a chain of robots linked by shared landmarks that reaches a robot that
sees the target. When a landmark match is ambiguous, the path finder asks robots clarifying
questions (the "negotiation"). All models are pretrained; nothing is trained per environment.

- Perception agent: runs on each robot. Grounding DINO finds objects; a vision-language model
  (now Qwen2.5-VL-3B; BLIP-2 before) answers questions about each crop (color, material, yes/no).
- Path-finder agent: one shared agent on a central device. It links objects across robots,
  asks clarifying questions, and picks the most trustworthy chain (Dijkstra on -log confidence,
  with the target as a final node, so the whole path is compared, not just the first hop).
- Navigation: FakeNavigator for now (always "reaches"). ViNT comes later, after matching is reliable.
- Plain Python on purpose (no LangGraph/LangChain), so the architecture stays easy to follow.

## Living documents (keep them updated)
docs/system_design.md and docs/experimental_plan.md: the design and plan agreed for the professor
(first drafts 2026-12-14). The user pastes them into Google Docs for the professor. Whenever the design, methods,
experiments, environments or results change, update the matching section AND add a line to the document's
change log; change the "Last updated" date at the top. Written for the professor: precise but plain.
Chosen approach (user, 2026-12-14): cost-aware decision policy as the core, with an LLM as the language module
(questions, answers, description matching); an LLM that decides by itself (P2) is a comparison condition.

## Objective (agreed with the user 2026-12-10; approved by the professor 2026-12-14)
Design AI agents that help a robot reach a target it can't see while sharing as little data as possible.
- Role of the AI agents: DECIDE what to do when unsure. The path-finder agent picks one action after each new
  piece of information: ask a question / request a photo / ask a robot to move and look again / try a different
  robot / send the route / say "I don't know". Robot agents report, answer, send photos and move when asked.
  Grounding DINO, Qwen and LightGlue are tools, not agents.
- Today the agents only follow fixed rules. The AI agent must beat a fixed rule (words, then photos, then move)
  on the same cases, or it isn't justified. Measure: correct/wrong routes, KB shared, distance moved.

## How the user likes to work
- Plain, simple, step-by-step explanations; avoid jargon.
- When changing code, show the exact edits ("replace this with this") or make them directly;
  don't hand over a zip of the whole project.
- Save run logs under clear names (e.g. pair1_qwen_oneprompt.txt). They become the results table.
- Change one thing at a time between comparison runs, so results stay comparable.

## Code (agent_poc_v2/)
- comms.py: Message dataclass and MessageBus. Envelope: message_id, task_id, reply_to, type,
  sender, receiver, payload. Message types: homing_request, observation_request/report,
  clarification_question/answer, image_request/report (two-image check), route_instruction,
  progress_update, no_route_found. (search_request is designed but not built.)
- robot.py: RobotAgent, FakePerceiver, FakeNavigator. FakePerceiver passes each scene object's
  "label" through (scenario.py objects have labels; same_kind needs them). No bbox, so spatial
  context is neutral in run_demo.py. on_image_request sends perceiver.crops[object_id] as JPEG
  bytes (None if the perceiver has no crops, e.g. FakePerceiver).
- pair_check.py: side_by_side() joins two crops (both scaled to 320 px high, max 480 wide, 24 px
  white gap); same_object() asks Qwen "Is the {label} in the left photo the very same {label} as the
  one in the right photo ...? Answer yes or no." Returns (said_yes, confidence).
  Found unreliable (see "Two-image check with Qwen" below).
- try_pair_prompts.py <case> [picture folder]: re-asks the saved joined pictures with 4 wordings,
  plus left/right swapped and SAME-crop sanity checks; answer key from run D's results.
  split() cuts a joined picture back into its two crops at the white gap.
- real_perceiver.py: RealPerceiver. Runs Grounding DINO one prompt at a time, keeping the
  higher-scoring box when two prompts box the same thing; crops each box with padding; asks
  "What color is the {label}?" and "What is the {label} made of?". short_answer() strips filler
  words, the "'s" contraction and the label's own words, but keeps the label word when nothing else
  is left ("concrete"). only_colors() keeps real color words only. answer() asks "Is this {query}?".
- matching.py: key_words, Jaccard similarity, object_similarity(). Field-wise comparison;
  divides by the number of fields asked, so an unanswered field counts as not agreeing.
- path_finder.py:
  - same_kind() compares the main noun (last word of the label), so "metal fence" != "metal grate".
  - uniqueness() returns 1 / (the most same-kind objects on either robot). Link confidence is
    multiplied by it: a match on a common object (light pole, building) proves little.
    SCENE_WEIGHTING = True adds a scene part: x 2 / (number of robots in the task reporting this
    kind, at least 2). False reproduces the old behaviour (ablation switch).
  - LINK_MIN = 0.25: links below this, after weighting, are dropped. This applies in link_pair's
    final block and in on_clarification_answer (written as if/else, so the "all answers in ->
    plan route" step still runs).
  - The ambiguity loop ranks candidates by similarity * context factor and skips asking when
    (best adjusted score) * uniqueness * obj confidence < LINK_MIN.
  - ANSWER_MIN = 0.4: a robot's "yes" below this counts as "none". Raise to about 0.7 for Qwen.
  - Link confidence = similarity * min(DINO scores) * uniqueness * context factor, capped at 1.0
    (Dijkstra uses -log, so >1 would break it). Target confidence =
    DINO score * the robot's yes-probability. Route confidence = product over hops.
  - Spatial context (CONTEXT_MATCHING = True, CONTEXT_K = 3): an object's surroundings are the
    main nouns of the CONTEXT_K objects whose bbox centres are nearest in the same image
    (neighbour_kinds). context_factor = 0.5 + Jaccard overlap of the two robots' neighbour-kind
    sets: no overlap x0.5, half x1.0, all x1.5; x1.0 if either object has no bbox or no neighbours.
    Used (a) on the final link confidence in link_pair and on_clarification_answer, before LINK_MIN,
    and (b) to rank candidates in the ambiguity loop AND to pick each object's best match, so a
    clear context difference settles a tie without a question. Log lines end with
    "(context x1.17: shared column, statue)". False = exactly the previous behaviour and log text
    (checked byte-for-byte on 6 cases). task.links tuples are unchanged: (x, ox, y, oy, conf).
    Note: with K = 3 the third-nearest object is often far away and still counts.
  - Two-image check (PAIR_CHECK, default False; PAIR_YES_MIN = 0.5; PAIR_SAVE_DIR = "pair_checks").
    Links that pass LINK_MIN (in link_pair and on_clarification_answer, via add_link) go to
    task.unverified instead of task.links. When all questions are answered, finish_linking sends one
    image_request per robot for the crops it needs; when every image_report is in, check_pair asks
    Qwen per link. "yes" with confidence >= PAIR_YES_MIN keeps the link with its confidence
    UNCHANGED (a gate only, so the result is run D's links minus the rejected ones); anything else
    drops it. A missing crop keeps the link unchecked. Joined pictures are saved as
    pair_checks/<task>/<objA>_<objB>_YES0.83.jpg (git-ignored). False = byte-identical run_demo.py
    output (checked). Not checked: candidates that never reached LINK_MIN, and a rejected best match
    does not fall back to the second-best.
- run_real.py: one scenario from scenario_real.py (PHOTO_FOLDER, ROBOT_PHOTOS, PROMPTS, TARGET,
  TARGET_LABEL). Sets MATCH_MIN = 1.0 (all fields must agree). The first robot listed is the
  requester. Prints the agent log, each robot's objects, and the final route.
- model_clients.py: detect() -> DINO_URL/detect (default http://127.0.0.1:8000);
  describe() -> BLIP2_URL/describe with header x-token = BLIP2_TOKEN.

- match_photos.py (written by the user): LightGlue photo matcher. find_matches() + count_good_points();
  MIN_POINTS = 62 = same place. Self-test numbers: 412 / 140 / 9.
- PHOTO_LINKS in path_finder.py (default False; added by the user 2026-12-10): True = every robot sends its whole
  photo (photo_request / photo_report) and robots are linked by photo instead of words. Run:
  `python -c "import path_finder as p; p.PHOTO_LINKS=True; import run_benchmark as r; r.main()" [case_id]`
- experiments/: one-off test scripts (no Qwen needed): fresh.py (fresh cases), place.py and deep.py (SIFT vs
  LightGlue), active_eval.py, words.py, replay2.py (run_benchmark with run D's saved answers).

## Running the model servers
- Grounding DINO (tiny, locally on the user's Ubuntu laptop, RTX 2060 6 GB). Run from visual-homing/
  (where model_server.py is), in its own terminal, and leave it running:
  ```bash
  cd /run/media/natitedros/DATA/Projects/WAVN-agentic-navigation/WAVN-agentic-navigation/visual-homing
  source .venv/bin/activate
  uvicorn model_server:app --host 127.0.0.1 --port 8000
  ```
  Check it from another terminal: `python test_servers.py`. Stop it with Ctrl+C.
- Qwen2.5-VL-3B on a Colab T4: qwen_server.ipynb (float16). It serves the same /describe endpoint
  as the old BLIP-2 server and prints the two lines to export:
  `export BLIP2_URL=...` (no trailing slash) and `export BLIP2_TOKEN=...`.
  The variable names stayed BLIP2_*, so client code is unchanged. The token is a password: keep it out of git.
- test_servers.py checks both servers.

## Results so far (own photos, sports-complex at night)
- 2-robot pair, shared concrete block: BLIP-2 gave no route ("shade brown" vs "light gray");
  Qwen gave the correct route (overall 0.41). Same detections, so the only change was the model.
- Negative pair (nothing shared): no route, which is correct.
- 4 robots with Qwen: first a false A->D route through two different light poles, plus a
  "metal fence" = "metal grate" link. After the main-noun check and distinctiveness weighting:
  no route. That is correct, because A's real landmarks were never detected.
- Remaining weaknesses: Grounding DINO mislabels objects (a board as "concrete block", hurdles as
  "small goal frame") and misses some landmarks; repeated look-alike objects; exact word overlap
  misses synonyms ("buxus sempervirens" vs "plants").

## TartanGround benchmark (automatic answer key)
Development set: Antiquity3D, Data_diff/P1000. Folder layout under the route:
image_lcam_front/, depth_lcam_front/, seg_lcam_front/, and pose_lcam_front.txt from metadata.zip.
Folders may be nested (image_lcam_front/image_lcam_front/); the scripts handle that.
Images are 640x640 with a 90° field of view: fx = fy = cx = cy = 320.
Poses are NED (x y z qx qy qz qw). Depth PNGs are float32 packed in RGBA: `.view("<f4")`.

Several trajectories of ONE environment can be combined (more viewpoints, more shared landmarks).
Each kept frame has a unique frame key "<trajectory folder name>f<frame:04d>", e.g. "P1000f0120";
robots are "robot_<key>" (exactly one underscore: real_perceiver.py builds object IDs from
name.split('_')[-1]). Underscores in a folder name become "-".

BENCH_DIR (environment variable, default ".") is the folder all benchmark scripts read and write:
world_objects.json, scenarios/, bench_logs/, benchmark_results.json, check_objects/.
Use it for test runs: `BENCH_DIR=test_run python build_world_objects.py`.

1. build_world_objects.py: settings TRAJ_DIRS (list of trajectory folders), MAX_FRAMES (per
   trajectory, 700), SPACING_M (2 m), THRESHOLD 0.45, PROMPTS. For each trajectory: its own poses and
   depth, one frame every SPACING_M. Runs DINO one prompt at a time (detect_one_prompt_at_a_time),
   median depth of the box centre -> world xyz. Then groups detections from ALL trajectories:
   same main noun within same_object_m(label) (1.5 m; building 8, wall 6, staircase 6 via
   SAME_OBJECT_BY_KIND) = same object_uid. Writes world_objects.json with "traj_dirs", "frames"
   (key, traj, frame, image, position), "objects" (uid, label, xyz, frames = keys, trajs) and
   "detections" (with key and traj). Prints frames per trajectory and objects seen from 2+ trajectories.
   P1000 run: 45 frames, 217 detections -> 102 objects, 45 seen from 2+ frames.
2. check_world_objects.py: crop strips per object in check_objects/, each crop labelled with its
   frame key, and every trajectory of the object represented. Eyeball check: about 2 odd crops in ~50.
3. check_trajectories.py: checks that the trajectories share one world frame (start points,
   trajectories_topdown.png, side-by-side closest views across trajectories in closest_views/,
   and the position spread of objects seen from several trajectories). Run it before trusting a
   multi-trajectory answer key.
4. make_scenarios.py: 20 positive cases (requester can't see the target; a true chain of
   1-3 hops; 1-2 distractors; robots shuffled) and 10 negative cases (no true chain). Targets are
   kinds with at most RARE_MAX instances, seen from at least MIN_TARGET_FRAMES = 2 frames, confirmed
   by verify_targets.py, and (in-case rule) the only object of its kind among the case's robots. Frame keys are
   kept in sorted lists so SEED gives the same cases every run. Writes scenarios/case_XXX.json.
   On P1000 alone the target rule leaves only 2 targets (both pedestals): too few, needs more trajectories.
5. run_benchmark.py [case_id ...]: runs the real agents (Qwen, MATCH_MIN = 1.0, target question
   "a {label}") and caches each frame's perception. Each case's results row also holds "run" (all
   reported objects with boxes, links, target hits, route), so it can be scored again without Qwen.
6. referee.py: the scoring (2026-12-10; replaces the 1.5 m box-centre rule, which mis-scored big
   objects). Two boxes are the same object if they show the same physical surface: project box A's
   pixels into robot B's photo with depth + pose, count those visible and inside box B, and the
   reverse (better direction >= 0.30, worse >= 0.10). A route is right only if every hop uses a real
   link and the last robot sees the real target. Recall = linkable robot pairs that were linked.
   make_scenarios.py uses the same referee for its true chains. The object_uid grouping in
   build_world_objects.py still uses 1.5 m, but only to choose targets.
7. rescore_runs.py [results.json ...]: scores saved runs again (default: runs A-D) into
   results_rescored.json. Old runs get their boxes from case_boxes.json.

Adding trajectories: put every folder in TRAJ_DIRS, adjust PROMPTS for the environment, then run
build_world_objects -> check_world_objects -> check_trajectories -> make_scenarios -> run_benchmark.

## ModularNeighborhood benchmark: how it was repaired (2026-12-01)
Environment: ModularNeighborhood, Data_diff/P1001 + P1003 (shared world frame confirmed:
same stop-sign corner in the closest views; objects seen from both trajectories agree to <1.5 m).
The first run (results_nbhd_broken.json: 0 true links, 0/20 routes) was a broken TEST, not broken agents:
- Most targets and shared landmarks were boxes under 32 px, which RealPerceiver never reports.
  Fix: build_world_objects.py MIN_BOX_PX = 32. Rebuild: 1308 detections -> 782 objects,
  264 seen from 2+ frames, 45 from both trajectories (build_nbhd_minbox.log).
- Rare-kind "targets" were Grounding DINO mistakes (vans as "mailbox", porches/lattices as
  "chimney", a power pole as "street lamp"); Qwen rightly said no. Fix: verify_targets.py asks Qwen
  "Is this a <label>?" on up to 4 crops per candidate (YES_MIN = 0.6, at least half must say yes),
  writes verified_targets.json + verify_targets/ pictures; make_scenarios.py uses only verified
  targets (USE_VERIFIED_TARGETS). On 11 rare candidates only the STOP sign was real.
- Target rule changed from "rare in the whole scene" to an in-case rule: in each case only the
  target robot sees the target's kind, and exactly one object of it (chain robots, requester and
  distractors see none). RARE_MAX = 100 only excludes house/hedge (in almost every photo).
  84 candidates (fence, car, pole + rare kinds) before Qwen verification.
- Real agent weakness seen in the broken run: look-alike houses/hedges/poles linked between
  robots 30-280 m apart ("green hedge made of bushes"). Visible true house links mostly dropped
  by uniqueness. This is what two-image verification should address.
Pipeline now: build_world_objects -> check_trajectories -> verify_targets (Qwen) ->
make_scenarios -> run_benchmark.

## ModularNeighborhood results, corrected scoring (2026-12-10)
Same runs and cases as the 2026-12-01 table below, re-scored with referee.py. USE THESE NUMBERS.
| Run | Real links | Precision | Recall (robot pairs) | Correct routes | Wrong routes | False routes (neg) |
|---|---|---|---|---|---|---|
| A baseline (both off)     | 18 of 57 | 0.316 | 0.275 | 2/20 | 5/20 | 4/10 |
| B + SCENE_WEIGHTING       |  6 of 19 | 0.316 | 0.078 | 1/20 | 2/20 | 0/10 |
| C SCENE_WEIGHTING+CONTEXT |  9 of 19 | 0.474 | 0.137 | 2/20 | 2/20 | 0/10 |
| D CONTEXT only            | 17 of 51 | 0.333 | 0.255 | 2/20 | 7/20 | 1/10 |
- No word-based setting stands out: 1-2 of 20 routes. Run D is NOT better than the baseline.
- Checked: route results are the same for 7 threshold settings; all 20 positive cases have a true
  chain and no negative case does; the 5 cases that changed in run D were confirmed by eye.

## New case set and photo matching (2026-12-10)
- scenarios_active/ (make_active_scenarios.py): 60 cases. now = solvable from the first photos; move = only
  after a robot drives up to 8 m and looks again; never = not solvable.
  Run: `SCENARIO_DIR=scenarios_active python run_benchmark.py`.
- Photo matching tests (experiments/place.py; target check assumed perfect on the 60 cases):
  | Links from | old 30: routes, wrong | new now+move, staying | new now+move, look again |
  |---|---|---|---|
  | SIFT, whole photo (>= 12 points)      | 9/20, 1 wrong  | 1/40, 5 wrong | 3/40, 9 wrong  |
  | LightGlue, whole photo (>= 62 points) | 10/20, 0 wrong | 4/40, 0 wrong | 16/40, 0 wrong |
- The 62 was picked after seeing these cases. Checked on fresh ones (23 solvable): 2/23 staying, 7/23 with look
  again, 0 wrong; 1 false route in 20 never cases (the same cobblestone texture is used 70 m apart). USE THESE
  instead of 16/40. Look again tries every possible move: about 11x more photo comparisons.
- Full real run with PHOTO_LINKS (results_photo_links.json, old 30 cases, real Qwen):
  | | Words only (run D) | Photos |
  |---|---|---|
  | Correct / wrong routes | 2/20, 7/20 | 9/20, 0/20 |
  | False routes (neg) | 1/10 | 0/10 |
  | Real links | 17 of 51 | 28 of 28 |
  | KB sent per case | 3.3 | 277.5 |
  11 missed: 8 = photos of at least one hop too different, 2 (003, 010) = Qwen did not confirm the target, 1 (001) = both.
  900 s in total, but 19 s with saved DINO/Qwen answers: the time goes into those models, not into sharing photos.
- Words as a hard first filter halve the routes (10 -> 5): use words to choose what to check first, not to rule out.

## Old ModularNeighborhood results (2026-12-01, 1.5 m rule: do not use): 30 cases (20 positive, 10 negative), Qwen, ANSWER_MIN 0.5
68 Qwen-verified targets (car, fence, pole, road sign). Same cases for all four runs.
| Run | Real links | Wrong links | Precision | Recall | Correct routes | Wrong routes | False routes (neg) |
|---|---|---|---|---|---|---|---|
| A baseline (both off)             | 10 | 47 | 0.175 | 0.25  | 1/20 | 6/20 | 4/10 |
| B + SCENE_WEIGHTING               |  1 | 18 | 0.053 | 0.00  | 0/20 | 3/20 | 0/10 |
| C SCENE_WEIGHTING + CONTEXT       |  3 | 16 | 0.158 | 0.056 | 0/20 | 4/20 | 0/10 |
| D CONTEXT only                    |  8 | 43 | 0.157 | 0.167 | 3/20 | 6/20 | 1/10 |
Files: results_nbhd_{baseline,scene,context,context_only}.json and bench_logs_nbhd_* (same names).
- Target finding works: in A, 17/20 positives had the target confirmed; every target hop in every
  route was correct. All failures are wrong landmark links.
- Wrong links are mostly look-alike houses and hedges (A: 32 house + 11 hedge of 47).
  All 10 real links in A were houses or hedges, so they are also the only usable landmarks.
- Scene weighting cannot tell a real house link from a fake one; it weakens all of them (x0.2),
  so it removes false routes but also nearly all real links. Context's max x1.5 cannot undo that (C).
- Context alone (D) is the best so far: 3/20 routes, 1/10 false routes. But 20 cases is small:
  1 vs 3 routes is 2 cases, and Qwen is not fully deterministic. Use N_POSITIVE = 50 to confirm.

## Two-image check with Qwen (2026-12-05/06): does NOT work with joined crops
Why we tried it: in run D, 10 of 11 wrong route hops were look-alike houses/hedges/fences/poles.
Words ("white house made of wood") lose the details that tell them apart, so the path finder showed
Qwen both crops (PAIR_CHECK) and asked "same object?". Settings = run D + PAIR_CHECK.
1. case_019 benchmark run (results_nbhd_pair_check_case019.json, bench_logs_nbhd_pair_check_case019/,
   pictures in pair_checks_case019/case_019/). Same 5 candidate links as run D (2 real, 3 wrong).
   Qwen got 2/5 right: it DROPPED both real links (a hedge and a house in two almost pixel-identical
   photos, frames P1003f0623/f0647) and KEPT a wrong house link (an open pavilion vs a two-storey
   house). Result: missed (no route); run D had a wrong route.
2. Question-wording test: try_pair_prompts.py case_019 pair_checks_case019 -> pair_prompts_case019.txt.
   4 wordings x (original, left/right swapped, SAME-crop = left crop next to an exact copy of itself):
   | Wording | Right on 5 pairs | "yes" on 5 SAME-crop checks |
   |---|---|---|
   | current (the pair_check.py question: "the very same ..., not just one that looks similar") | 2/5 | 2/5 |
   | plain ("Do the left photo and the right photo show the same {label}?") | 4/5 | 4/5 |
   | two_cameras ("two robots in different places ... the same {label}?") | 3/5 | 2/5 |
   | details ("compare shape, colour, windows, roof ... do they match?") | 3/5 | 2/5 |
   - Qwen often says "no" to an exact copy of the same crop: it is not really comparing the halves.
   - Swapping left and right sometimes flips the answer (layout, not content, drives it).
   - Confidences sit at 0.50-0.80 whether right or wrong; plain's "yes" on the true hedge was 0.50/0.51.
   - plain's 4/5 is not trustworthy: random coin flips get >= 4/5 about 1 time in 5.
Conclusion: Qwen2.5-VL-3B + one joined picture is not a reliable "same object?" judge; changing the
wording will not fix it. The 30-case run was NOT done. PAIR_CHECK stays False by default; the message
flow (image_request/report, gate in check_pair) is fine and can be reused with another judge.
Untried alternative: send Qwen the two crops as two separate images (needs a qwen_server.ipynb change;
still the same 3B model).

## Next steps (in order, updated 2026-12-14; the full plan is docs/experimental_plan.md section 9)
0. Repository clean-up (user wants it, after the 2026-12-15 meeting): archive code from earlier directions.
1. Fixed-rule baseline, on scenarios_active/: words first, then photos, then move. Needs: photos requested only
   for the pairs worth checking (today every robot sends one), a "move" action (the new photo comes from the
   case's can_move_to), and counting KB shared and metres moved. Words only set the order of checking.
2. Adaptive decision-maker (P1): cost-aware policy with calibrated probabilities, LLM as language module
   (docs/system_design.md section 6). LLM-only decider (P2) as a comparison. Same cases, compare with the fixed rule.
   Risk: Qwen 3B may be too weak as the LLM.
3. Second environment: another TartanGround one, with left/right/back cameras so turning can be tested.
Fix along the way: "never" cases are too easy (robots far apart); repeated ground textures cause false photo
matches; Qwen misses some targets.
Later: RealNavigator with ViNT (weights vint.pth; 85x64 input, context 5; earlier tests: straight driving fine,
turns untested). Routes are only planned today, not driven.
Dropped: DINOv2 embeddings as the "same object?" judge (replaced by LightGlue), word embeddings (they make
matching looser).
