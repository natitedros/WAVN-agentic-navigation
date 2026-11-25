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

## How the user likes to work
- Plain, simple, step-by-step explanations; avoid jargon.
- When changing code, show the exact edits ("replace this with this") or make them directly;
  don't hand over a zip of the whole project.
- Save run logs under clear names (e.g. pair1_qwen_oneprompt.txt). They become the results table.
- Change one thing at a time between comparison runs, so results stay comparable.

## Code (agent_poc_v2/)
- comms.py: Message dataclass and MessageBus. Envelope: message_id, task_id, reply_to, type,
  sender, receiver, payload. Message types: homing_request, observation_request/report,
  clarification_question/answer, route_instruction, progress_update, no_route_found.
  (search_request is designed but not built.)
- robot.py: RobotAgent, FakePerceiver, FakeNavigator. FakePerceiver passes each scene object's
  "label" through (scenario.py objects have labels; same_kind needs them). No bbox, so spatial
  context is neutral in run_demo.py.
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
- run_real.py: one scenario from scenario_real.py (PHOTO_FOLDER, ROBOT_PHOTOS, PROMPTS, TARGET,
  TARGET_LABEL). Sets MATCH_MIN = 1.0 (all fields must agree). The first robot listed is the
  requester. Prints the agent log, each robot's objects, and the final route.
- model_clients.py: detect() -> DINO_URL/detect (default http://127.0.0.1:8000);
  describe() -> BLIP2_URL/describe with header x-token = BLIP2_TOKEN.

## Running the model servers
- Grounding DINO (tiny, locally on the user's Ubuntu laptop, RTX 2060 6 GB):
  `uvicorn model_server:app --host 127.0.0.1 --port 8000`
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
   rare kinds (at most RARE_MAX = 5 instances) AND detected from at least MIN_TARGET_FRAMES = 2
   frames (one-frame detections may be DINO false positives, e.g. a phantom bench). Frame keys are
   kept in sorted lists so SEED gives the same cases every run. Writes scenarios/case_XXX.json.
   On P1000 alone the target rule leaves only 2 targets (both pedestals): too few, needs more trajectories.
5. run_benchmark.py [case_id ...]: runs the real agents (Qwen, MATCH_MIN = 1.0, target question
   "a {label}") and caches each frame's perception. Looks up each robot's pose and depth through
   its frame key (its own trajectory). Judges each link by the world positions of both boxes.
   Reports link precision, link recall, route success, wrong routes, false routes on negatives,
   and per-hop route_hops (printed for WRONG/FALSE routes). Still reads the old one-trajectory
   world_objects.json ("traj_dir", robot_f<frame>) so old case sets can be re-scored.

Adding trajectories: put every folder in TRAJ_DIRS, adjust PROMPTS for the environment, then run
build_world_objects -> check_world_objects -> check_trajectories -> make_scenarios -> run_benchmark.

## Current status (paused 2026-11-24): ModularNeighborhood benchmark gives 0 true links
Main environment chosen: ModularNeighborhood, trajectories Data_diff/P1001 and P1003
(TRAJ_DIRS in build_world_objects.py). Settings used: MAX_FRAMES = None (the overlap is at
P1001 frame ~933 / P1003 frame ~1061, beyond the old limit of 700), surface prompts removed
(road, sidewalk, cobblestone), PROMPTS = fence, hedge, car, chimney, house, pole, chair,
stop sign, road sign, mailbox, fire hydrant, street lamp, bench, trash can. RARE_MAX = 25 in
make_scenarios.py (5 left only one target, an unreachable fire hydrant).
- Shared world frame: confirmed. The closest view pair (P1001f0933 vs P1003f1061, 4.4 m apart)
  shows the same stop-sign corner; 60 objects are seen from both trajectories, spread 0.06-1.45 m.
- make_scenarios: 18 targets (road sign, chimney, mailbox, bench, trash can, fire hydrant);
  20 positive + 10 negative cases; 16/20 positives mix trajectories, 9 true chains cross them.
- run_benchmark on all 30 cases (which feature switches were on is unrecorded; file
  defaults are SCENE_WEIGHTING = CONTEXT_MATCHING = True): route success 0/20, false routes 0/10,
  link precision 0.0 (0 of ~16 links made were judged true), link recall 0.0. ~30 s per case.
  NOT YET INVESTIGATED. Next session, start by reading bench_logs/case_0XX.txt for a few cases.
  Leads to check, in this order:
  1. Are the links really all wrong, or is the scorer wrong? 0 true out of ~16 is suspicious.
     For one link, print answer_key_uid() for both objects (uid, world position) and compare
     with world_objects.json. Check FRAME_INFO / DEPTH_FILES / POSES lookups per trajectory.
  2. Does the perceiver see the same objects as the answer key? RealPerceiver drops boxes
     under min_size = 32 px; build_world_objects does not; the answer key also drops objects
     beyond MAX_DEPTH_M = 40.
  3. Is the target ever confirmed? Look for "confirms ... is the target" in the logs.
  4. Too many look-alikes (303 houses, 219 hedges): uniqueness + SCENE_WEIGHTING may push every
     true link below LINK_MIN; try a run with both switches off.
  5. With RARE_MAX = 25, chain robots may see another instance of the target kind.

## Next steps (in order)
1. Fix the ModularNeighborhood benchmark (see Current status), then run it three times on the
   same cases: baseline (SCENE_WEIGHTING and CONTEXT_MATCHING off), + scene weighting,
   + spatial context. Save as bench_logs_nbhd_* / results_nbhd_*.json.
2. (Done) Main environment chosen: ModularNeighborhood P1001 + P1003.
3. Add improvements one at a time and re-score after each:
   - Spatial context: match small groups of objects using box geometry (left of, in front of).
   - Two-image verification: send the other robot's crop and ask Qwen "Are these the same object?".
     This is the planned centre of the "negotiation" contribution.
   - Image-embedding similarity (DINOv2 or CLIP) on the crops.
   - Whole-view overlap check (place recognition) before linking.
4. Later: a RealNavigator with ViNT (weights vint.pth; 85x64 input, context 5; earlier tests:
   straight driving fine, turns untested), the search_request message, and a stronger "is this the target" check.
