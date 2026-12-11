"""
Step 5: turn world_objects.json into test cases for the agents.

Every frame kept by build_world_objects.py can be a "robot". Two frames truly share a
landmark if the referee says they saw the same physical object (referee.py). From that we build:

  positive cases: a requesting robot that can NOT see the target, plus a chain of robots
                  that truly connects it to a robot that can see the target, plus 1-2
                  unrelated robots as distractors. Right answer: a route.
  negative cases: a requesting robot, a robot that sees the target and 2-3 others, chosen
                  so that NO chain of true shared landmarks connects them. Right answer: no route.

Frames are identified by their key from build_world_objects.py (e.g. "P1000f0120"), so frames
from several trajectories can be mixed in one case. Robot names are "robot_<key>".

    python make_scenarios.py
Writes scenarios/case_001.json, case_002.json, ... (inside BENCH_DIR if set).
"""
import json
import os
import random
from collections import Counter, defaultdict, deque

from referee import Referee

N_POSITIVE = 20
N_NEGATIVE = 10
RARE_MAX = 100         # leave out kinds that are in almost every photo (house 303, hedge 213): a case
                       # where only one robot sees such a kind almost never exists.
                       # What makes a case fair is the in-case rule below, not rarity in the scene.
MIN_TARGET_FRAMES = 2 # a target must be detected from at least this many frames
                      # (a one-frame detection may be a Grounding DINO false positive)
USE_VERIFIED_TARGETS = True  # only use targets that verify_targets.py (Qwen) confirmed
MIN_HOPS, MAX_HOPS = 1, 3   # robots between requester and target robot: 0 to 2 (hops = links)
SEED = 7
BENCH_DIR = os.environ.get("BENCH_DIR", ".")
OUT_DIR = os.path.join(BENCH_DIR, "scenarios")


def main_noun(label):
    return label.lower().split()[-1]


def robot_name(key):
    """Exactly one underscore: real_perceiver.py builds object IDs from name.split('_')[-1]."""
    assert "_" not in key, key
    return f"robot_{key}"


def candidate_targets(W):
    """Objects that may be a target: a rare kind, seen from at least MIN_TARGET_FRAMES frames.
    Also used by verify_targets.py, so both scripts apply the same rule."""
    kind_count = Counter(main_noun(o["label"]) for o in W["objects"])
    rare = [o for o in W["objects"] if kind_count[main_noun(o["label"])] <= RARE_MAX]
    targets = [o for o in rare if len(o["frames"]) >= MIN_TARGET_FRAMES]
    print(f"{len(rare)} rare objects (kinds seen at most {RARE_MAX} times); "
          f"{len(rare) - len(targets)} removed because they were detected from fewer than "
          f"{MIN_TARGET_FRAMES} frames")
    return targets


def shortest_chain(start, goals, allowed, neighbors):
    """BFS from start to any goal frame, using only frames in `allowed`. Returns the frame list or None."""
    prev, queue = {start: None}, deque([start])
    while queue:
        f = queue.popleft()
        if f in goals:
            chain = []
            while f is not None:
                chain.append(f)
                f = prev[f]
            return chain[::-1]
        for n in sorted(neighbors[f]):
            if n in allowed and n not in prev:
                prev[n] = f
                queue.append(n)
    return None


def main():
    random.seed(SEED)
    W = json.load(open(os.path.join(BENCH_DIR, "world_objects.json")))
    if "traj_dirs" not in W:
        raise SystemExit("world_objects.json is from the old one-trajectory version. Rerun build_world_objects.py.")
    images = {f["key"]: f["image"] for f in W["frames"]}
    labels = {o["uid"]: o["label"] for o in W["objects"]}
    uids_in = defaultdict(set)
    for d in W["detections"]:
        uids_in[d["key"]].add(d["object_uid"])
    # keys are strings: keep them in a sorted list (set order of strings changes between runs,
    # which would make the cases different every time even with the same SEED)
    all_frames = sorted(images)
    kinds_in = {f: {main_noun(labels[u]) for u in uids_in[f]} for f in all_frames}
    kind_n_in = {f: Counter(main_noun(labels[u]) for u in uids_in[f]) for f in all_frames}

    # In-case rule: inside one case, only the target robot sees the target's kind, and it sees
    # exactly one object of that kind. Then "Is one of these a car?" has exactly one right answer.
    def target_frames(t):
        kind = main_noun(t["label"])
        return {f for f in t["frames"] if kind_n_in[f][kind] == 1}

    def without_kind(kind):
        return {f for f in all_frames if kind not in kinds_in[f]}

    # Frames that truly share at least one object. Same referee as the scoring, so a case can not be
    # built on a chain that the benchmark would then call wrong (or the other way around).
    print("Finding which frames truly share an object (a minute or two)...")
    neighbors = Referee(W).linked_frames()

    targets = candidate_targets(W)
    if USE_VERIFIED_TARGETS:
        vfile = os.path.join(BENCH_DIR, "verified_targets.json")
        if not os.path.exists(vfile):
            raise SystemExit(f"No {vfile}. Run verify_targets.py first (needs Qwen), "
                             "or set USE_VERIFIED_TARGETS = False.")
        verified = {uid for uid, v in json.load(open(vfile)).items() if v["verified"]}
        before = len(targets)
        targets = [t for t in targets if t["uid"] in verified]
        print(f"{before - len(targets)} removed because Qwen did not confirm them (verify_targets.py)")
    print(f"{len(targets)} possible targets: {sorted({t['label'] for t in targets})}")
    if not targets:
        raise SystemExit("No targets left. Look at verify_targets/ and consider other PROMPTS or a higher RARE_MAX.")

    def make_case(kind, target, robots_frames, chain):
        requester = robots_frames[0]
        return {
            "kind": kind,
            "expected": "route" if kind == "positive" else "no_route",
            "robots": {robot_name(f): images[f] for f in robots_frames},   # requester first
            "frames": {robot_name(f): f for f in robots_frames},
            "requester": robot_name(requester),
            "target_uid": target["uid"],
            "target_label": target["label"],
            "target_description": target["label"],
            "target_xyz": target["xyz"],
            "true_chain": [robot_name(f) for f in chain] if chain else None,
        }

    cases, seen = [], set()
    tries = 0
    while len([c for c in cases if c["kind"] == "positive"]) < N_POSITIVE and tries < 5000:
        tries += 1
        t = random.choice(targets)
        goal = target_frames(t)
        kind = main_noun(t["label"])
        requesters = [f for f in all_frames if f not in t["frames"] and kind not in kinds_in[f] and uids_in[f]]
        if not goal or not requesters:
            continue
        r = random.choice(requesters)
        # the robots in between must not see the target's kind either
        chain = shortest_chain(r, goal, without_kind(kind) | goal, neighbors)
        if not chain or not (MIN_HOPS <= len(chain) - 1 <= MAX_HOPS):
            continue
        others = [f for f in all_frames if f not in chain and kind not in kinds_in[f]]
        distractors = random.sample(others, min(len(others), random.choice([1, 2])))
        key = ("p", t["uid"], r)
        if key in seen:
            continue
        seen.add(key)
        middle = chain[1:] + distractors
        random.shuffle(middle)                      # don't hand the agent the chain in order
        cases.append(make_case("positive", t, [r] + middle, chain))

    tries = 0
    while len([c for c in cases if c["kind"] == "negative"]) < N_NEGATIVE and tries < 5000:
        tries += 1
        t = random.choice(targets)
        kind = main_noun(t["label"])
        goal = sorted(target_frames(t))
        if not goal:
            continue
        tf = random.choice(goal)
        pool = [f for f in all_frames if f not in t["frames"] and kind not in kinds_in[f] and uids_in[f]]
        if len(pool) < 3:
            continue
        r, *others = random.sample(pool, random.choice([3, 4]))
        robots_frames = [r] + others + [tf]
        if shortest_chain(r, {tf}, set(robots_frames), neighbors):
            continue                                # a true chain exists -> not a negative case
        key = ("n", t["uid"], r)
        if key in seen:
            continue
        seen.add(key)
        middle = others + [tf]
        random.shuffle(middle)
        cases.append(make_case("negative", t, [r] + middle, None))

    os.makedirs(OUT_DIR, exist_ok=True)
    for i, c in enumerate(cases, 1):
        c["case_id"] = f"case_{i:03d}"
        with open(os.path.join(OUT_DIR, c["case_id"] + ".json"), "w") as f:
            json.dump(c, f, indent=1)
        hops = len(c["true_chain"]) - 1 if c["true_chain"] else "-"
        print(f"{c['case_id']}  {c['kind']:8}  target={c['target_label']:12}  robots={len(c['robots'])}  true hops={hops}")
    print(f"\nWrote {len(cases)} cases to {OUT_DIR}/ "
          f"({sum(c['kind'] == 'positive' for c in cases)} positive, {sum(c['kind'] == 'negative' for c in cases)} negative)")


if __name__ == "__main__":
    main()
