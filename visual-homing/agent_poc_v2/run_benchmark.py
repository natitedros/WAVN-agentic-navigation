"""
Step 6: run the agents on every test case in scenarios/ and score them against the answer key.

Needs the same setup as run_real.py: Grounding DINO server running, and the Qwen Colab server
with BLIP2_URL / BLIP2_TOKEN exported.

    python run_benchmark.py              # all cases
    python run_benchmark.py case_003     # just one (good for a first try)

Each case's full agent log goes to bench_logs/<case>.txt. Scores go to benchmark_results.json.
All files are read from / written to BENCH_DIR if set (e.g. BENCH_DIR=test_run python run_benchmark.py).

How a run is judged: see referee.py (two boxes are the same object if they show the same physical
surface). What the agents did is saved next to the scores, so rescore_runs.py can score a run again
without Qwen.
"""
import contextlib
import copy
import glob
import io
import json
import os
import sys
import time

import path_finder
from comms import MessageBus
from path_finder import PathFinderAgent
from real_perceiver import RealPerceiver
from robot import FakeNavigator, RobotAgent
from build_world_objects import BENCH_DIR
from referee import SCENARIO_DIR, Referee, summarize, summarize_groups

# Same settings as run_real.py
path_finder.MATCH_MIN = 1.0
path_finder.TARGET_MIN = 0.5

W = json.load(open(os.path.join(BENCH_DIR, "world_objects.json")))
PROMPTS = W["settings"]["prompts"]
REFEREE = Referee(W)
# scenarios/ -> bench_logs/, benchmark_results.json; scenarios_active/ -> bench_logs_active/, ..._active.json
SUFFIX = os.path.basename(os.path.normpath(SCENARIO_DIR)).removeprefix("scenarios")
LOG_DIR = os.path.join(BENCH_DIR, "bench_logs" + SUFFIX)
RESULTS_FILE = os.path.join(BENCH_DIR, f"benchmark_results{SUFFIX}.json")


# ---------- perception cache: a frame's detections + Qwen answers are computed once ----------
class CachedPerceiver(RealPerceiver):
    _result = None

    def detect(self, extra_prompts=()):
        if self._result is None:
            self._result = super().detect(extra_prompts)
        return copy.deepcopy(self._result)


_perceivers = {}


def get_perceiver(name, photo, target_label):
    key = (name, photo, target_label)
    if key not in _perceivers:
        _perceivers[key] = CachedPerceiver(name, photo, PROMPTS)
    return _perceivers[key]


# ---------- run + score one case ----------
def run_case(case):
    bus = MessageBus()
    bus.register(PathFinderAgent(robots=case["robots"]))
    for name, photo in case["robots"].items():
        bus.register(RobotAgent(name, get_perceiver(name, photo, case["target_label"]), FakeNavigator()))
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        bus.agents[case["requester"]].request_homing(f"a {case['target_label']}", task_id=case["case_id"],
                                                     target_label=case["target_label"])
        bus.run()
    return bus, log.getvalue()


def size(x):
    """Bytes of a message payload: (everything, only pictures)."""
    if isinstance(x, bytes):
        return len(x), len(x)
    if isinstance(x, dict):
        parts = [size(v) for v in x.values()] + [(sum(len(str(k)) + 4 for k in x) + 2, 0)]
    elif isinstance(x, (list, tuple)):
        parts = [size(v) for v in x] + [(2 * len(x) + 2, 0)]
    else:
        parts = [(len(json.dumps(x)), 0)]
    return sum(p[0] for p in parts), sum(p[1] for p in parts)


def what_happened(case, bus):
    """Everything the referee needs, as plain data that can be saved."""
    task = bus.agents["path_finder"].tasks[case["case_id"]]
    route = next((m for m in reversed(bus.log) if m.type == "route_instruction"), None)
    labels = {(m.sender, o["object_id"]): o["label"]
              for m in bus.log if m.type == "observation_report" for o in m.payload["objects"]}
    sizes = [size(m.payload) for m in bus.log]
    return {
        "data_sent": {"total_kb": round(sum(s[0] for s in sizes) / 1024, 1),
                      "pictures_kb": round(sum(s[1] for s in sizes) / 1024, 1)},
        "objects": task.reports,
        "links": [{"robots": [x, y], "objects": [ox["object_id"], oy["object_id"]],
                   "label": ox["label"], "confidence": round(conf, 3)} for x, ox, y, oy, conf in task.links],
        "target_hits": {r: {"object": o["object_id"], "confidence": round(c, 3)}
                        for r, (o, c) in task.target_hits.items()},
        "route": [{"robot": h["via_robot"], "object": h["landmark_id"],
                   "label": labels.get((h["via_robot"], h["landmark_id"]), "view"),
                   "is_target": bool(h.get("is_target"))} for h in route.payload["hops"]] if route else None,
    }


def main():
    paths = sorted(glob.glob(os.path.join(SCENARIO_DIR, "case_*.json")))
    if len(sys.argv) > 1:
        paths = [p for p in paths if any(a in p for a in sys.argv[1:])]
    os.makedirs(LOG_DIR, exist_ok=True)
    results, start = [], time.time()
    for p in paths:
        case = json.load(open(p))
        t0 = time.time()
        bus, log = run_case(case)
        with open(os.path.join(LOG_DIR, case["case_id"] + ".txt"), "w") as f:
            f.write(log)
        run = what_happened(case, bus)
        r = {**REFEREE.score(case, run), "run": run}
        results.append(r)
        print(f"{r['case_id']}  {r['kind']:8}  {r['outcome']:20}  links {r['links_true']}/{r['links_made']} true, "
              f"linked {r['linkable_pairs_found']}/{r['linkable_pairs']} robot pairs  ({time.time() - t0:.0f}s)")
        if r["outcome"] in ("WRONG route", "FALSE route"):
            for h in r["route_hops"]:
                tag = "TARGET" if h["is_target"] else "hop   "
                print(f"      {tag} {h['robot']} {h['object']} [{h['label']}] "
                      f"{'ok' if h['ok'] else 'WRONG'}")

    summary = summarize(results)
    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k:26} {v}")
    groups = summarize_groups(results)
    for g, v in groups.items():
        print(f"  group {g:20} right {v['right']}/{v['cases']}, missed {v['missed']}, wrong {v['wrong']}")
    print(f"  total time                 {time.time() - start:.0f}s")
    json.dump({"summary": summary, "groups": groups, "cases": results}, open(RESULTS_FILE, "w"), indent=1)
    print(f"\nSaved {RESULTS_FILE}; per-case agent logs in {LOG_DIR}/")


if __name__ == "__main__":
    main()
