"""
The referee: decides whether two boxes show the same physical object, and scores a run with that.

Why it exists: the first scoring rule compared the two BOX CENTRES ("same object if within 1.5 m").
That fails for big things. The centre of a house's box lands on a different wall from every
viewpoint, so real house and hedge links were scored as wrong.

How it decides now ("shared surface"): take the pixels inside box A, use the depth image and the
camera pose to find where each one is in the world, and look those points up in robot B's photo.
Count the points that B can really see (nothing in front of them) AND that fall inside box B.
Do the same from B to A. Two boxes show the same object if enough of each is visible in the other.

Nothing here calls Qwen or Grounding DINO: it only needs boxes. So a saved run can be scored again
at any time (rescore_runs.py).
"""
import itertools
import json
import os
from collections import defaultdict

import numpy as np

from build_world_objects import (BENCH_DIR, CX, CY, FX, FY, find_pngs, frame_number, load_depth,
                                 load_poses, main_noun, quat_to_matrix, traj_name)

# Which test cases to use: SCENARIO_DIR=scenarios_active python run_benchmark.py
SCENARIO_DIR = os.environ.get("SCENARIO_DIR", os.path.join(BENCH_DIR, "scenarios"))

# Two boxes are the same object if the better direction shares at least SAME_HIGH of its pixels and
# the worse one at least SAME_LOW (one is often much lower: a close-up sees only part of a far view).
SAME_HIGH = 0.30
SAME_LOW = 0.10
SAME_VIEW = 0.10         # photo links (label "view"): share of one photo that is visible in the other
MAX_DEPTH_M = 80.0       # ignore sky and very far background
PIXEL_STEP = 4           # check every 4th pixel of a box (fast, and plenty)


class Referee:
    def __init__(self, world):
        """world = the contents of world_objects.json."""
        self.world = world
        if "traj_dirs" in world:
            dirs = {traj_name(t): t for t in world["traj_dirs"]}
            self.info = {f["key"]: (f["traj"], f["frame"]) for f in world["frames"]}
            key = "key"
        else:                                  # old one-trajectory world_objects.json
            dirs = {"": world["traj_dir"]}
            self.info = {f["frame"]: ("", f["frame"]) for f in world["frames"]}
            key = "frame"
        self.poses = {t: load_poses(d) for t, d in dirs.items()}
        self.depth_files = {t: {frame_number(p): p for p in find_pngs(d, "depth_lcam_front")}
                            for t, d in dirs.items()}
        self.detections_in = defaultdict(list)       # frame -> the answer key's detections there
        self.detections_of = defaultdict(list)       # object uid -> [(frame, box), ...]
        for d in world["detections"]:
            self.detections_in[d[key]].append(d)
            self.detections_of[d["object_uid"]].append((d[key], d["box"]))
        self._depth, self._coarse, self._scores = {}, {}, {}

    # ---------- geometry ----------
    def depth(self, frame):
        if frame not in self._depth:
            traj, n = self.info[frame]
            self._depth[frame] = load_depth(self.depth_files[traj][n])
        return self._depth[frame]

    def camera(self, frame):
        traj, n = self.info[frame]
        pose = self.poses[traj][n]
        return quat_to_matrix(*pose[3:7]), pose[:3]

    def world_points(self, frame, box=None, step=PIXEL_STEP):
        """The world positions of the pixels inside a box (or of the whole photo)."""
        depth = self.depth(frame)
        h, w = depth.shape
        x0, y0, x1, y1 = box if box is not None else (0, 0, w - 1, h - 1)
        u, v = np.meshgrid(np.arange(max(0, int(x0)), min(w - 1, int(x1)) + 1, step),
                           np.arange(max(0, int(y0)), min(h - 1, int(y1)) + 1, step))
        u, v = u.ravel(), v.ravel()
        z = depth[v, u]
        ok = np.isfinite(z) & (z > 0) & (z < MAX_DEPTH_M)
        u, v, z = u[ok], v[ok], z[ok]
        body = np.stack([z, (u - CX) / FX * z, (v - CY) / FY * z], axis=1)   # forward, right, down
        R, t = self.camera(frame)
        return body @ R.T + t

    def look_up(self, points, frame):
        """Where world points land in a photo: (u, v, is it really visible there)."""
        depth = self.depth(frame)
        h, w = depth.shape
        R, t = self.camera(frame)
        body = (points - t) @ R
        z = body[:, 0]
        safe = np.where(z > 0.1, z, np.nan)
        u, v = body[:, 1] / safe * FX + CX, body[:, 2] / safe * FY + CY
        inside = (z > 0.1) & (u >= 0) & (u < w - 0.5) & (v >= 0) & (v < h - 0.5)
        visible = np.zeros(len(points), bool)
        i = np.where(inside)[0]
        seen = depth[np.round(v[i]).astype(int), np.round(u[i]).astype(int)]
        # same depth = we see the point itself; a smaller depth = something is in front of it
        visible[i] = np.abs(seen - z[i]) < np.maximum(0.3, 0.05 * z[i])
        return u, v, visible

    def shared_surface(self, frame_a, box_a, frame_b, box_b):
        """(low, high): the share of each box's pixels that the other robot sees inside ITS box."""
        key = (frame_a, tuple(box_a), frame_b, tuple(box_b))
        if key not in self._scores:
            shares = []
            for f1, b1, f2, b2 in ((frame_a, box_a, frame_b, box_b), (frame_b, box_b, frame_a, box_a)):
                points = self.world_points(f1, b1)
                if not len(points):
                    shares.append(0.0)
                    continue
                u, v, visible = self.look_up(points, f2)
                in_box = (u >= b2[0]) & (u <= b2[2]) & (v >= b2[1]) & (v <= b2[3])
                shares.append(float((visible & in_box).mean()))
            self._scores[key] = (min(shares), max(shares))
        return self._scores[key]

    def same_object(self, frame_a, obj_a, frame_b, obj_b):
        """obj = anything with a "label" and a "bbox"."""
        if main_noun(obj_a["label"]) != main_noun(obj_b["label"]):
            return False
        low, high = self.shared_surface(frame_a, obj_a["bbox"], frame_b, obj_b["bbox"])
        return high >= SAME_HIGH and low >= SAME_LOW

    def views_meet(self, frame_a, frame_b):
        """Quick first check on whole photos: can either robot see anything the other one sees?"""
        for f1, f2 in ((frame_a, frame_b), (frame_b, frame_a)):
            if f1 not in self._coarse:
                self._coarse[f1] = self.world_points(f1, step=32)
            if len(self._coarse[f1]) and self.look_up(self._coarse[f1], f2)[2].any():
                return True
        return False

    def view_overlap(self, frame_a, frame_b):
        """The share of one photo that the other robot really sees too (the better direction)."""
        shares = []
        for f1, f2 in ((frame_a, frame_b), (frame_b, frame_a)):
            points = self.world_points(f1, step=8)
            shares.append(float(self.look_up(points, f2)[2].mean()) if len(points) else 0.0)
        return max(shares)

    def is_target(self, case, frame, obj):
        """Is this object the case's target? Compared with every sighting of it in the answer key."""
        return any(self.same_object(frame, obj, f, {"label": case["target_label"], "bbox": box})
                   for f, box in self.detections_of[case["target_uid"]])

    def linked_frames(self):
        """frame -> set of frames that truly share an object (used by make_scenarios.py)."""
        linked = defaultdict(set)
        as_obj = {f: [{"label": d["label"], "bbox": d["box"]} for d in ds]
                  for f, ds in self.detections_in.items()}
        for a, b in itertools.combinations(sorted(as_obj), 2):
            if self.views_meet(a, b) and any(self.same_object(a, oa, b, ob)
                                             for oa in as_obj[a] for ob in as_obj[b]):
                linked[a].add(b)
                linked[b].add(a)
        return linked

    # ---------- scoring ----------
    def score(self, case, run):
        """run = what the agents did, as saved by run_benchmark.py:
             objects: {robot: [{object_id, label, bbox, ...}]}
             links:   [{robots: [x, y], objects: [id_x, id_y], label, confidence}]
             route:   [{robot, object, label, is_target}] or None"""
        frames = case["frames"]
        objects = {(r, o["object_id"]): o for r, objs in run["objects"].items() for o in objs}

        links = []
        for l in run["links"]:
            (x, y), (ox, oy) = l["robots"], l["objects"]
            if l["label"] == "view":           # a photo link: no objects, judge the two photos
                overlap = self.view_overlap(frames[x], frames[y])
                links.append({**l, "true": overlap >= SAME_VIEW, "view_overlap": round(overlap, 2)})
                continue
            a, b = objects[(x, ox)], objects[(y, oy)]
            low, high = self.shared_surface(frames[x], a["bbox"], frames[y], b["bbox"])
            links.append({**l, "true": self.same_object(frames[x], a, frames[y], b),
                          "shared_surface": [round(low, 2), round(high, 2)]})

        # Robot pairs that a perfect matcher could link, from the boxes the robots reported
        linkable = {frozenset((x, y)) for x, y in itertools.combinations(frames, 2)
                    if any(self.same_object(frames[x], a, frames[y], b)
                           for a in run["objects"].get(x, []) for b in run["objects"].get(y, []))}
        linked = {frozenset(l["robots"]) for l in links if l["true"]}

        # A route is right only if EVERY hop uses a real link and the last robot sees the real target
        route_hops, previous = [], case["requester"]
        for h in run["route"] or []:
            if h["is_target"]:
                ok = self.is_target(case, frames[h["robot"]], objects[(h["robot"], h["object"])])
            else:
                ok = any(l["true"] for l in links
                         if set(l["robots"]) == {previous, h["robot"]} and h["object"] in l["objects"])
                previous = h["robot"]
            route_hops.append({**h, "ok": bool(ok)})

        if case["expected"] == "route":
            outcome = ("missed (no route)" if not route_hops else
                       "correct route" if all(h["ok"] for h in route_hops) else "WRONG route")
        else:
            outcome = "FALSE route" if route_hops else "correct (no route)"
        return {"case_id": case["case_id"], "kind": case["kind"], "group": case.get("group"), "outcome": outcome,
                "links_made": len(links), "links_true": sum(l["true"] for l in links),
                "linkable_pairs": len(linkable), "linkable_pairs_found": len(linkable & linked),
                "route_hops": route_hops, "links": links}


def summarize(results):
    pos = [r for r in results if r["kind"] == "positive"]
    neg = [r for r in results if r["kind"] == "negative"]
    made, true = sum(r["links_made"] for r in results), sum(r["links_true"] for r in results)
    pairs, found = sum(r["linkable_pairs"] for r in results), sum(r["linkable_pairs_found"] for r in results)
    count = lambda rows, outcome: f"{sum(r['outcome'] == outcome for r in rows)}/{len(rows)}"
    return {
        "cases": len(results),
        "links_made": made,
        "links_true": true,
        "link_precision": round(true / made, 3) if made else None,
        "link_recall": round(found / pairs, 3) if pairs else None,     # of the robot pairs that could be linked
        "route_success": count(pos, "correct route"),
        "wrong_routes": count(pos, "WRONG route"),
        "missed_routes": count(pos, "missed (no route)"),
        "false_routes_on_negatives": count(neg, "FALSE route"),
        **data_sent(results),
    }


def data_sent(results):
    """Average KB per case: everything the agents sent, and how much of it was pictures."""
    rows = [r["run"]["data_sent"] for r in results if r.get("run", {}).get("data_sent")]
    if not rows:
        return {}
    return {"kb_per_case": round(sum(r["total_kb"] for r in rows) / len(rows), 1),
            "kb_per_case_pictures": round(sum(r["pictures_kb"] for r in rows) / len(rows), 1)}


def summarize_groups(results):
    """For scenarios_active/: how many cases of each group got the right answer."""
    out = {}
    for r in results:
        if r.get("group"):
            g = out.setdefault(r["group"], {"cases": 0, "right": 0, "missed": 0, "wrong": 0})
            g["cases"] += 1
            g["right" if r["outcome"].startswith("correct") else
              "missed" if r["outcome"].startswith("missed") else "wrong"] += 1
    return out


def load_referee():
    return Referee(json.load(open(os.path.join(BENCH_DIR, "world_objects.json"))))
