"""
The shared path-finding agent (runs on the central device).

What it does for one homing request:
  1. Ask every robot what it sees                (observation_request)
  2. Find which robots see the target
  3. Link robots that see the same landmark      (the landmark graph)
     - if a match is ambiguous, ask a clarifying question first
     - PAIR_CHECK: ask the two robots for their crops and let Qwen judge "same object?"
  4. Pick the most trustworthy chain of links    (route_instruction)
  5. Follow progress; if a landmark is lost, remove that link and re-plan
"""
import heapq
import itertools
import math
from collections import deque
from io import BytesIO

from sympy import ask

import pair_check
from comms import Agent
from matching import key_words, object_similarity, similarity

LINK_MIN = 0.25 
SCENE_WEIGHTING = False   # False = the old behaviour (to reproduce the baseline)
MATCH_MIN = 0.3          # below this, two descriptions are not the same thing
TARGET_MIN = 0.5         # how close a description must be to the target description
AMBIGUITY_MARGIN = 0.1   # two candidates closer than this = ask a question
ANSWER_MIN = 0.5
CONTEXT_MATCHING = True  # False must reproduce the behaviour without spatial context exactly
CONTEXT_K = 3            # how many nearest neighbours define an object's surroundings
PHOTO_LINKS = False      # True = link robots by matching their photos instead of their words
PAIR_CHECK = False       # two-image verification; False = exactly the behaviour without it
PAIR_YES_MIN = 0.5       # Qwen's "yes, same object" must be at least this sure, or the link is dropped
PAIR_SAVE_DIR = "pair_checks"   # joined pictures are saved here (one folder per task); None = don't save


def same_kind(a, b):
    """Same kind of object only if the main noun (last word of the label) matches.
    'metal fence' vs 'metal grate' -> False, 'light pole' vs 'pole' -> True."""
    label_a = a["label"] if isinstance(a, dict) else a
    label_b = b["label"] if isinstance(b, dict) else b
    return label_a.lower().split()[-1] == label_b.lower().split()[-1]


def uniqueness(obj, objects_a, objects_b, all_reports=None):
    """Local part: 1/4 if one of the two robots sees four objects of this kind.
    Scene part: weaker still if many robots in the task report this kind."""
    n_a = sum(same_kind(obj, o) for o in objects_a)
    n_b = sum(same_kind(obj, o) for o in objects_b)
    u = 1.0 / max(n_a, n_b, 1)
    if SCENE_WEIGHTING and all_reports:
        n_robots = sum(any(same_kind(obj, o) for o in objs) for objs in all_reports.values())
        u *= 2.0 / max(n_robots, 2)
    return u

def main_noun(obj):
    """The kind of an object, by the same rule as same_kind(): last word of the label."""
    return obj["label"].lower().split()[-1]


def bbox_centre(obj):
    x0, y0, x1, y1 = obj["bbox"]
    return (x0 + x1) / 2, (y0 + y1) / 2


def neighbour_kinds(obj, report):
    """Kinds (main nouns) of the CONTEXT_K objects closest to obj in the same robot's image
    (distance between bbox centres, in pixels). Empty set if obj has no bbox or stands alone."""
    if not obj.get("bbox"):
        return set()
    others = [o for o in report if o is not obj and o.get("bbox")]
    if not others:
        return set()
    cx, cy = bbox_centre(obj)
    others.sort(key=lambda o: math.hypot(bbox_centre(o)[0] - cx, bbox_centre(o)[1] - cy))
    return {main_noun(o) for o in others[:CONTEXT_K]}


def context_factor(obj_a, report_a, obj_b, report_b):
    """How much the surroundings agree: 0.5 + Jaccard overlap of the two neighbour-kind sets
    (no overlap x0.5, half x1.0, all x1.5). Neutral x1.0 if either object has no neighbours,
    or if CONTEXT_MATCHING is off. Returns (factor, shared kinds)."""
    if not CONTEXT_MATCHING:
        return 1.0, set()
    kinds_a = neighbour_kinds(obj_a, report_a)
    kinds_b = neighbour_kinds(obj_b, report_b)
    if not kinds_a or not kinds_b:
        return 1.0, set()
    shared = kinds_a & kinds_b
    return 0.5 + len(shared) / len(kinds_a | kinds_b), shared


def context_note(factor, shared):
    """Text for the log, e.g. ' (context x1.17: shared column, statue)'. Empty when the feature is off."""
    if not CONTEXT_MATCHING:
        return ""
    if factor == 1.0 and not shared:
        return " (context x1.00: no neighbours to compare)"
    return f" (context x{factor:.2f}: shared {', '.join(sorted(shared)) or 'nothing'})"


class Task:
    def __init__(self, task_id, requester, target):
        self.task_id = task_id
        self.requester = requester
        self.target = target
        self.target_label = None   # what kind of object the target is, if the requester knows
        self.waiting_for = set()   # robots we still expect a report from
        self.reports = {}          # robot -> list of objects it sees
        self.links = []            # (robot_x, obj_x, robot_y, obj_y, confidence)
        self.target_hits = {}      # robot -> (object, confidence)
        self.questions = {}        # message_id -> what the question was about
        self.position = requester  # whose area the requesting robot is in now
        self.unverified = []       # PAIR_CHECK: links waiting for the two-image check (same tuples as links)
        self.images = {}           # PAIR_CHECK: (robot, object_id) -> JPEG bytes of the crop
        self.waiting_images = set()   # PAIR_CHECK: robots we still expect an image_report from
        self.photos = {}              # robot -> its photo
        self.waiting_photos = set()   # robots we still expect a photo from

class PathFinderAgent(Agent):
    def __init__(self, robots):
        super().__init__("path_finder")
        self.robots = list(robots)     # robots known to be online (in a real system: from heartbeats)
        self.tasks = {}

    # 1. A robot asks for help --------------------------------------------------------
    def on_homing_request(self, msg):
        task = Task(msg.task_id, msg.sender, msg.payload["target_description"])
        task.target_label = msg.payload.get("target_label")
        self.tasks[msg.task_id] = task
        task.waiting_for = set(self.robots)
        self.think(f"{msg.sender} wants to reach \"{task.target}\". Asking all {len(self.robots)} robots what they see.")
        self.send("observation_request", "all",
                  {"target_description": task.target, "target_label": task.target_label},
                  task_id=task.task_id)

    def on_observation_report(self, msg):
        task = self.tasks[msg.task_id]
        task.reports[msg.sender] = msg.payload["objects"]
        task.waiting_for.discard(msg.sender)
        if not task.waiting_for:
            self.build_graph(task)

    # 2 + 3. Find the target and link robots through shared landmarks -----------------
    def build_graph(self, task):
        self.think("All reports in. Looking for the target and for shared landmarks.")
        if task.target_label:
            self.ask_about_target(task)          # confirm the target by asking
        else:
            for robot, objects in task.reports.items():   # no label given: compare words
                for obj in objects:
                    score = similarity(obj["description"], task.target)
                    if score >= TARGET_MIN:
                        task.target_hits[robot] = (obj, score * obj["confidence"])
                        self.think(f"{robot} sees the target: \"{obj['description']}\" (match {score:.2f})")

        if PHOTO_LINKS:
            self.ask_for_photos(task)
        else:
            names = sorted(task.reports)
            for i, x in enumerate(names):
                for y in names[i + 1:]:
                    self.link_pair(task, x, y)

        if not task.questions:
            self.finish_linking(task)

    def ask_about_target(self, task):
        """Every robot that saw something of the target's kind is asked whether it is the target."""
        kind = {"label": task.target_label}
        for robot, objects in task.reports.items():
            candidates = [o for o in objects if same_kind(o, kind)]
            if not candidates:
                continue
            self.think(f"{robot} saw {len(candidates)} object(s) of the target's kind ({task.target_label}). "
                       f"Asking {robot} whether one of them is the target.")
            q = self.send("clarification_question", robot,
                          {"about_object_ids": [o["object_id"] for o in candidates],
                           "query": task.target,
                           "question": f"Is one of these \"{task.target}\"?",
                           "purpose": "target"},
                          task_id=task.task_id)
            task.questions[q.message_id] = {"kind": "target", "robot": robot, "options": candidates}

    def link_pair(self, task, x, y):
        # each pair: (obj in x, obj in y, similarity, similarity * context factor, (factor, shared kinds))
        pairs = []
        for ox in task.reports[x]:
            for oy in task.reports[y]:
                if not same_kind(ox, oy):
                    continue
                score = object_similarity(ox, oy)
                if score < MATCH_MIN:
                    continue
                ctx = context_factor(ox, task.reports[x], oy, task.reports[y])
                pairs.append((ox, oy, score, score * ctx[0], ctx))
        unsure = set()

        # One object in x matches two objects in y about equally well -> ask y (and the reverse).
        # Candidates are ranked by similarity * context, so clearly different surroundings settle a tie.
        for asker, other, side in ((x, y, 0), (y, x, 1)):
            for obj in task.reports[asker]:
                cands = sorted((p for p in pairs if p[side] is obj), key=lambda p: -p[3])
                if len(cands) >= 2 and cands[0][3] - cands[1][3] < AMBIGUITY_MARGIN:
                    if cands[0][3] * uniqueness(obj, task.reports[x], task.reports[y], task.reports) * obj["confidence"] < LINK_MIN:
                        continue      # even a perfect answer couldn't make this link strong enough
                    options = [p[1 - side] for p in cands]
                    self.think(f"\"{obj['description']}\" ({asker}) matches {len(options)} objects in {other} "
                               f"equally well ({cands[0][3]:.2f} vs {cands[1][3]:.2f}). Asking {other} to clarify.")
                    q = self.send("clarification_question", other,
                                  {"about_object_ids": [o["object_id"] for o in options],
                                   "query": obj["description"],
                                   "question": f"Which of these is \"{obj['description']}\"?"},
                                  task_id=task.task_id)
                    task.questions[q.message_id] = {"kind": "link", "asker": asker, "obj": obj,
                                                    "other": other, "options": options}
                    unsure.update(id(p) for p in cands)

        # Everything else: accept a pair if each is the other's best match (by similarity * context)
        for p in pairs:
            ox, oy, score, _, (f, shared) = p
            if id(p) in unsure:
                continue
            best_for_x = max((q for q in pairs if q[0] is ox), key=lambda q: q[3])
            best_for_y = max((q for q in pairs if q[1] is oy), key=lambda q: q[3])
            if best_for_x[1] is oy and best_for_y[0] is ox:
                conf = score * min(ox["confidence"], oy["confidence"])
                u = uniqueness(ox, task.reports[x], task.reports[y], task.reports)
                conf *= u
                conf = min(conf * f, 1.0)     # above 1 would give a negative cost in the route search
                if conf < LINK_MIN:
                    if CONTEXT_MATCHING:
                        self.think(f"Skipping {x} <-> {y}: \"{ox['label']}\" link too weak "
                                   f"(common x{u:.2f}, confidence {conf:.2f}){context_note(f, shared)}")
                    else:
                        self.think(f"Skipping {x} <-> {y}: \"{ox['label']}\" is too common "
                                f"(x{u:.2f}, confidence {conf:.2f})")
                    continue
                self.add_link(task, (x, ox, y, oy, conf),
                              f"Link {x} <-> {y}: \"{ox['description']}\" = \"{oy['description']}\" "
                              f"(confidence {conf:.2f}){context_note(f, shared)}")

    def on_clarification_answer(self, msg):
        task = self.tasks[msg.task_id]
        q = task.questions.pop(msg.reply_to)
        picked = msg.payload["selected_object_id"]
        if msg.payload.get("confidence", 0) < ANSWER_MIN:
            picked = None
        chosen = next((o for o in q["options"] if o["object_id"] == picked), None)

        if q["kind"] == "target":
            if chosen:
                conf = msg.payload["confidence"] * chosen["confidence"]
                task.target_hits[q["robot"]] = (chosen, conf)
                self.think(f"{q['robot']} confirms {picked} is the target: \"{chosen['description']}\" "
                           f"(confidence {conf:.2f})")
            else:
                self.think(f"{q['robot']} says none of its candidates is the target.")
        else:
            if chosen:
                conf = msg.payload["confidence"] * min(q["obj"]["confidence"], chosen["confidence"])
                u = uniqueness(q["obj"], task.reports[q["asker"]], task.reports[q["other"]], task.reports)
                conf *= u
                f, shared = context_factor(q["obj"], task.reports[q["asker"]], chosen, task.reports[q["other"]])
                conf = min(conf * f, 1.0)     # above 1 would give a negative cost in the route search
                note = context_note(f, shared)
                if conf >= LINK_MIN:
                    self.add_link(task, (q["asker"], q["obj"], q["other"], chosen, conf),
                                  f"{q['other']} says {picked}. Link {q['asker']} <-> {q['other']}: "
                                  f"\"{q['obj']['description']}\" (confidence {conf:.2f}){note}")
                elif CONTEXT_MATCHING:
                    self.think(f"{q['other']} picked one, but the \"{q['obj']['label']}\" link is too weak "
                           f"(common x{u:.2f}, confidence {conf:.2f}){note}. No link.")
                else:
                    self.think(f"{q['other']} picked one, but \"{q['obj']['label']}\" is too common "
                           f"(x{u:.2f}, confidence {conf:.2f}). No link.")
            else:
                self.think(f"{q['other']} could not confirm any of them. No link.")

        if not task.questions:
            self.finish_linking(task)

    # 3b. Two-image verification (PAIR_CHECK) ----------------------------------------
    def add_link(self, task, link, text):
        """Accept a link, or with PAIR_CHECK on, keep it aside until Qwen has compared the two crops."""
        if PAIR_CHECK:
            task.unverified.append(link)
            self.think(f"[to check by picture] {text}")
        else:
            task.links.append(link)
            self.think(text)

    def finish_linking(self, task):
        """All questions answered. Without PAIR_CHECK (or nothing to check): plan the route.
        With it: ask each robot for the crops of its objects in the waiting links."""
        if task.waiting_photos:
            return
        if not PAIR_CHECK or not task.unverified:
            self.plan_route(task)
            return
        wanted = {}
        for x, ox, y, oy, _ in task.unverified:
            wanted.setdefault(x, []).append(ox["object_id"])
            wanted.setdefault(y, []).append(oy["object_id"])
        self.think(f"{len(task.unverified)} link(s) to check by picture. "
                   f"Asking {len(wanted)} robot(s) for their crops.")
        task.waiting_images = set(wanted)
        for robot, ids in sorted(wanted.items()):
            self.send("image_request", robot, {"object_ids": sorted(set(ids))}, task_id=task.task_id)

    def on_image_report(self, msg):
        task = self.tasks[msg.task_id]
        for object_id, jpeg in msg.payload["images"].items():
            task.images[(msg.sender, object_id)] = jpeg
        task.waiting_images.discard(msg.sender)
        if task.waiting_images:
            return
        for link in task.unverified:
            self.check_pair(task, link)
        task.unverified = []
        self.plan_route(task)

    def check_pair(self, task, link):
        """Qwen sees both crops side by side. "yes" (sure enough) keeps the link with its confidence
        unchanged; anything else drops it."""
        x, ox, y, oy, conf = link
        jpeg_x = task.images.get((x, ox["object_id"]))
        jpeg_y = task.images.get((y, oy["object_id"]))
        if jpeg_x is None or jpeg_y is None:
            task.links.append(link)
            self.think(f"No picture for {ox['object_id']} or {oy['object_id']}: link {x} <-> {y} kept unchecked.")
            return
        save_as = None
        if PAIR_SAVE_DIR:
            save_as = f"{PAIR_SAVE_DIR}/{task.task_id}/{ox['object_id']}_{oy['object_id']}"
        said_yes, p = pair_check.same_object(ox["label"], jpeg_x, jpeg_y, save_as=save_as)
        answer = f"{'yes' if said_yes else 'no'} ({p:.2f})"
        if said_yes and p >= PAIR_YES_MIN:
            task.links.append(link)
            self.think(f"Picture check {x} <-> {y}: same \"{ox['label']}\"? Qwen says {answer}. "
                       f"Link kept (confidence {conf:.2f}).")
        else:
            self.think(f"Picture check {x} <-> {y}: same \"{ox['label']}\"? Qwen says {answer}. Link dropped.")

    # 3c. Linking by photo (PHOTO_LINKS)
    def ask_for_photos(self, task):
        task.waiting_photos = set(task.reports)
        self.think(f"Asking {len(task.reports)} robots for their photos.")
        for robot in sorted(task.reports):
            self.send("photo_request", robot, {}, task_id=task.task_id)

    def on_photo_report(self, msg):
        task = self.tasks[msg.task_id]
        task.photos[msg.sender] = msg.payload["photo"]
        task.waiting_photos.discard(msg.sender)
        if task.waiting_photos:
            return
        names = sorted(task.photos)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                self.link_by_photo(task, x, y)
        if not task.questions:
            self.finish_linking(task)

    def link_by_photo(self, task, x, y):
        import match_photos      # here, so LightGlue only loads when it is needed
        points_x, points_y = match_photos.find_matches(BytesIO(task.photos[x]), BytesIO(task.photos[y]))
        good = match_photos.count_good_points(points_x, points_y)
        if good < match_photos.MIN_POINTS:
            self.think(f"Photos {x} <-> {y}: {good} matching points. No link.")
            return
        conf = good / (good + 20)     # more matching points = more trust
        view_x = {"object_id": f"{x}-view", "label": "view", "description": f"what {x} sees"}
        view_y = {"object_id": f"{y}-view", "label": "view", "description": f"what {y} sees"}
        task.links.append((x, view_x, y, view_y, conf))
        self.think(f"Photos {x} <-> {y}: {good} matching points. Link (confidence {conf:.2f}).")
        
    # 4. Choose the chain -------------------------------------------------------------
    def neighbours(self, task):
        graph = {r: [] for r in task.reports}
        for x, ox, y, oy, conf in task.links:
            graph[x].append((y, conf, oy))   # landmark as the next robot sees it
            graph[y].append((x, conf, ox))
        return graph

    def best_chain(self, task, start):
        """Most trustworthy chain: maximise the product of all confidences on the path, including
        how well the last robot sees the target (Dijkstra on -log, with the target as a final node)."""
        graph = self.neighbours(task)
        tie = itertools.count()            # breaks exact ties: hops hold dicts, which can't be compared
        queue, seen = [(0.0, start, next(tie), [])], set()
        while queue:
            cost, robot, _, hops = heapq.heappop(queue)
            if robot == "TARGET":
                return hops, cost          # the whole path, including how well the last robot sees the target
            if robot in seen:
                continue
            seen.add(robot)
            if robot in task.target_hits:
                obj, conf = task.target_hits[robot]
                if conf > 0:
                    heapq.heappush(queue, (cost - math.log(conf), "TARGET", next(tie), hops + [(robot, obj, conf)]))
            for nxt, conf, landmark in graph[robot]:
                if nxt not in seen and conf > 0:
                    heapq.heappush(queue, (cost - math.log(conf), nxt, next(tie), hops + [(nxt, landmark, conf)]))
        return None, None

    def fewest_hops(self, task, start):
        """What plain breadth-first search (as in DYSWIS) would pick, for comparison."""
        graph, queue, seen = self.neighbours(task), deque([[start]]), {start}
        while queue:
            path = queue.popleft()
            if path[-1] in task.target_hits:
                return path
            for nxt, _, _ in graph[path[-1]]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(path + [nxt])
        return None

    def plan_route(self, task):
        chain, cost = self.best_chain(task, task.position)
        if chain is None:
            self.think("No chain of shared landmarks reaches the target.")
            self.send("no_route_found", task.requester, {}, task_id=task.task_id)
            return
        robots = [task.position] + [r for r, _, _ in chain[:-1]]
        self.think(f"Most trustworthy chain: {' -> '.join(robots)} -> target "
                   f"(overall confidence {math.exp(-cost):.2f})")
        bfs = self.fewest_hops(task, task.position)
        if bfs and bfs != robots:
            self.think(f"(Fewest-hops search would have picked {' -> '.join(bfs)} instead.)")
        hops = []
        for n, (robot, landmark, conf) in enumerate(chain, start=1):
            hops.append({"hop": n, "via_robot": robot, "landmark_id": landmark["object_id"],
                         "landmark_description": landmark["description"],
                         "goal_image_ref": f"img/{robot}/{landmark['object_id']}.jpg",
                         "is_target": n == len(chain)})
        task.route = hops
        self.send("route_instruction", task.requester, {"hops": hops}, task_id=task.task_id)

    # 5. Follow progress and re-plan if needed ---------------------------------------
    def on_progress_update(self, msg):
        task = self.tasks[msg.task_id]
        p = msg.payload
        hop = task.route[p["hop"] - 1]
        if p["status"] == "reached":
            task.position = hop["via_robot"]
            if p["is_target"]:
                self.think(f"{task.requester} reached the target. Task done.")
        elif p["status"] == "lost_landmark":
            lost = p["landmark_id"]
            self.think(f"{task.requester} lost sight of \"{hop['landmark_description']}\". "
                       f"Removing that link and re-planning from {task.position}'s area.")
            task.links = [l for l in task.links if lost not in (l[1]["object_id"], l[3]["object_id"])]
            task.target_hits = {r: h for r, h in task.target_hits.items() if h[0]["object_id"] != lost}
            self.plan_route(task)
