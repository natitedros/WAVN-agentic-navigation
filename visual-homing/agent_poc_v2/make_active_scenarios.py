"""
Test cases for the question "when the robots are not sure, does the agent know what to do next?"

Three groups of cases:
  now    the first photos are enough. Right answer: a route, without moving anybody.
  move   the first photos are NOT enough, but they are once one or more robots drive a few metres
         and look again. Right answer: a route, after moving.
  never  not solvable, even with far more driving than allowed. Right answer: no route.

What keeps the groups honest:
  - "Solvable" uses a strict rule (the two robots share an object AND look at it from roughly the
    same side), "not solvable" a loose one (not even a shared object seen from opposite sides).
    Cases in between are left out, because nobody could say what the right answer is.
  - The requester can not find the target alone: it can't see it from anywhere within SOLO_M metres.
  - A move never counts if it ends next to the other robot (KEEP_OFF_M): that would be a trivial match.
  - Only the target robot's first photo shows the target's kind (as in make_scenarios.py).
Moving = another frame of the robot's own trajectory. Only front-camera photos exist for now, so
turning on the spot is not in here yet.

    python make_active_scenarios.py          # writes scenarios_active/ (the old scenarios/ is untouched)
    SCENARIO_DIR=scenarios_active python run_benchmark.py

No Qwen and no Grounding DINO needed; takes a few minutes.
"""
import itertools
import json
import os
import random
from collections import Counter, deque

import numpy as np

from build_world_objects import BENCH_DIR, main_noun
from make_scenarios import candidate_targets, robot_name
from referee import Referee

N_PER_GROUP = 20
MOVE_M = 8.0            # how far a robot may drive to look again
NEVER_M = 16.0          # a "never" case must stay unsolvable even with this much driving
SOLO_M = 16.0           # the requester must not see the target from anywhere this close
KEEP_OFF_M = 5.0        # a new viewpoint must stay this far from the other robot's photo
MAX_ANGLE = 60.0        # strict rule: the two cameras point at most this many degrees apart
MAX_HOPS = 3
MAX_PER_TARGET = 4      # in each group, so that one popular car does not become the whole test
SEED = 11
OUT_DIR = os.path.join(BENCH_DIR, "scenarios_active")


class Scene:
    """Everything about the frames that the case rules need."""

    def __init__(self, world):
        self.ref = Referee(world)
        self.images = {f["key"]: f["image"] for f in world["frames"]}
        self.keys = sorted(self.images)
        self.pos = {k: self.ref.camera(k)[1] for k in self.keys}
        self.forward = {k: self.ref.camera(k)[0][:, 0] for k in self.keys}
        # metres driven along the robot's own trajectory, up to each frame
        self.driven = {}
        for traj, poses in self.ref.poses.items():
            steps = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
            total = np.concatenate([[0.0], np.cumsum(steps)])
            for k in self.keys:
                if self.ref.info[k][0] == traj:
                    self.driven[k] = float(total[self.ref.info[k][1]])
        self.kinds = {k: Counter(main_noun(d["label"]) for d in self.ref.detections_in[k]) for k in self.keys}
        print("Finding which frames truly share an object...")
        self.loose = self.ref.linked_frames()
        self.strict = {a: {b for b in self.loose[a] if self.angle(a, b) <= MAX_ANGLE} for a in self.keys}
        self._views, self._sees = {}, {}

    def angle(self, a, b):
        return float(np.degrees(np.arccos(np.clip(self.forward[a] @ self.forward[b], -1, 1))))

    def apart(self, a, b):
        return float(np.linalg.norm(self.pos[a] - self.pos[b]))

    def views(self, k, metres):
        """The robot's own frames within this many metres of driving, nearest first."""
        if (k, metres) not in self._views:
            near = [(abs(self.driven[x] - self.driven[k]), x) for x in self.keys
                    if x != k and self.ref.info[x][0] == self.ref.info[k][0]]
            self._views[k, metres] = [(round(d, 1), x) for d, x in sorted(near) if d <= metres]
        return self._views[k, metres]

    def links_after_moving(self, a, b, metres, rule):
        """Every single move of one of the two robots that links them: [(metres, who, to which frame)]"""
        found = [(d, a, x) for d, x in self.views(a, metres) if b in rule[x] and self.apart(x, b) >= KEEP_OFF_M]
        found += [(d, b, x) for d, x in self.views(b, metres) if a in rule[x] and self.apart(x, a) >= KEEP_OFF_M]
        return sorted(found)

    def sees(self, frame, uid):
        """Could a camera in this frame see the object at all (whether or not a detector found it)?"""
        if (frame, uid) not in self._sees:
            self._sees[frame, uid] = any(
                f == frame or self.ref.look_up(self.ref.world_points(f, box, step=8), frame)[2].mean() > 0.05
                for f, box in self.ref.detections_of[uid])
        return self._sees[frame, uid]

    def near(self, k, metres):
        """All frames (of any trajectory) within this distance, in a straight line."""
        return [x for x in self.keys if self.apart(x, k) <= metres]


def chain(start, goal, robots, linked):
    """Shortest chain of robots from start to goal. linked(a, b) -> bool."""
    prev, queue = {start: None}, deque([start])
    while queue:
        a = queue.popleft()
        if a == goal:
            out = []
            while a is not None:
                out.append(a)
                a = prev[a]
            return out[::-1]
        for b in robots:
            if b not in prev and linked(a, b):
                prev[b] = a
                queue.append(b)
    return None


def classify(s, requester, target_robot, robots, target_uid):
    """("now" | "move" | "never" | None, chain, moves). None = too close to call."""
    strict_now = lambda a, b: b in s.strict[a]
    loose_now = lambda a, b: b in s.loose[a]
    found = chain(requester, target_robot, robots, strict_now)
    if found:
        return ("now", found, []) if len(found) - 1 <= MAX_HOPS else (None, None, None)
    if chain(requester, target_robot, robots, loose_now):
        return None, None, None
    moves = {frozenset(p): s.links_after_moving(*p, MOVE_M, s.strict) for p in itertools.combinations(robots, 2)}
    found = chain(requester, target_robot, robots,
                  lambda a, b: strict_now(a, b) or bool(moves[frozenset((a, b))]))
    if found:
        if len(found) - 1 > MAX_HOPS:
            return None, None, None
        needed = [(a, b, moves[frozenset((a, b))][0]) for a, b in zip(found, found[1:]) if not strict_now(a, b)]
        return "move", found, needed
    # "never" must be watertight: any robot may drive, two at once, right up to another robot
    reach = {r: {r} | {x for _, x in s.views(r, NEVER_M)} for r in robots}
    far = lambda a, b: any(x == y or y in s.loose[x] for x in reach[a] for y in reach[b])
    ends = [target_robot] + [r for r in robots if any(s.sees(x, target_uid) for x in reach[r])]
    if any(chain(requester, e, robots, far) for e in ends):
        return None, None, None
    return "never", None, []


def main():
    random.seed(SEED)
    world = json.load(open(os.path.join(BENCH_DIR, "world_objects.json")))
    verified = {u for u, v in json.load(open(os.path.join(BENCH_DIR, "verified_targets.json"))).items() if v["verified"]}
    s = Scene(world)
    targets = [t for t in candidate_targets(world) if t["uid"] in verified]
    print(f"{len(targets)} verified targets")

    cases, per_target, seen, tries = {"now": [], "move": [], "never": []}, Counter(), set(), 0
    while tries < 60000 and any(len(c) < N_PER_GROUP for c in cases.values()):
        tries += 1
        want = min(cases, key=lambda g: len(cases[g]))
        t = random.choice(targets)
        kind = main_noun(t["label"])
        goals = sorted(f for f in t["frames"] if s.kinds[f][kind] == 1)
        if not goals:
            continue
        goal = random.choice(goals)
        ok = lambda f: s.kinds[f][kind] == 0 and s.kinds[f] and f != goal
        # Build the robot team outwards from the target robot, so that useful teams are not rare
        team, at = [goal], goal
        for _ in range(random.choice([1, 2, 3])):
            if want == "now":
                pool = sorted(s.strict[at])
            elif want == "move":
                pool = sorted(s.strict[at] | {y for _, x in s.views(at, MOVE_M) for y in s.strict[x]})
            else:
                pool = s.keys
            pool = [f for f in pool if ok(f) and f not in team and all(s.apart(f, x) >= 2.0 for x in team)]
            if not pool:
                break
            at = random.choice(pool)
            team.append(at)
        requester = team[-1]
        if requester == goal:
            continue
        if any(s.sees(x, t["uid"]) for x in s.near(requester, SOLO_M)):
            continue
        others = [f for f in s.keys if ok(f) and f not in team]
        team += random.sample(others, min(len(others), random.choice([1, 2])))
        group, found, needed = classify(s, requester, goal, team, t["uid"])
        if group is None or len(cases[group]) >= N_PER_GROUP or per_target[group, t["uid"]] >= MAX_PER_TARGET \
                or (group, t["uid"], requester) in seen:
            continue
        seen.add((group, t["uid"], requester))
        per_target[group, t["uid"]] += 1
        middle = [f for f in team if f != requester]
        random.shuffle(middle)
        order = [requester] + middle
        cases[group].append({
            "group": group,
            "kind": "negative" if group == "never" else "positive",
            "expected": "no_route" if group == "never" else "route",
            "robots": {robot_name(f): s.images[f] for f in order},
            "frames": {robot_name(f): f for f in order},
            "requester": robot_name(requester),
            "target_uid": t["uid"], "target_label": t["label"], "target_description": t["label"],
            "target_xyz": t["xyz"],
            "true_chain": [robot_name(f) for f in found] if found else None,
            # one cheapest way to solve a "move" case: who drives where, to link up with whom
            "moves_needed": [{"robot": robot_name(who), "to_frame": x, "metres": d,
                              "links": [robot_name(a), robot_name(b)]} for a, b, (d, who, x) in needed],
            # where each robot could go: new photo -> metres of driving
            "can_move_to": {robot_name(f): {x: d for d, x in s.views(f, MOVE_M)} for f in order},
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    for old in os.listdir(OUT_DIR):
        if old.startswith("case_") and old.endswith(".json"):
            os.remove(os.path.join(OUT_DIR, old))
    n = 0
    for group, rows in cases.items():
        for c in rows:
            n += 1
            c["case_id"] = f"case_{group}_{n:03d}"
            json.dump(c, open(os.path.join(OUT_DIR, c["case_id"] + ".json"), "w"), indent=1)
        hops = Counter(len(c["true_chain"]) - 1 for c in rows if c["true_chain"])
        print(f"{group:6} {len(rows):3} cases | targets {dict(Counter(c['target_label'] for c in rows))} "
              f"| {len({c['target_uid'] for c in rows})} different targets | hops {dict(sorted(hops.items()))}")
    print(f"Wrote {n} cases to {OUT_DIR}/ after {tries} tries")


if __name__ == "__main__":
    main()
