"""
Score saved benchmark runs again with the current referee. No Qwen, no Grounding DINO.

    python rescore_runs.py                    # the ModularNeighborhood runs A-D
    python rescore_runs.py my_results.json    # any results file saved by run_benchmark.py

The original results files are not changed. The new scores go to results_rescored.json.

Runs made before 2026-12-10 did not save the robots' boxes, so for those the boxes are read from
case_boxes.json (made once by running Grounding DINO again on the same photos, same settings).
"""
import json
import os
import sys

from build_world_objects import BENCH_DIR
from referee import SCENARIO_DIR, load_referee, summarize

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {
    "A baseline": "results_nbhd_baseline.json",
    "B scene": "results_nbhd_scene.json",
    "C scene+context": "results_nbhd_context.json",
    "D context": "results_nbhd_context_only.json",
}


def saved_run(result, case, boxes):
    """What the agents did in one case, from a saved results row."""
    if "run" in result:
        return result["run"]
    return {"objects": {robot: boxes[frame] for robot, frame in case["frames"].items()},
            "links": [{k: l[k] for k in ("robots", "objects", "label", "confidence")} for l in result["links"]],
            "route": [{k: h[k] for k in ("robot", "object", "label", "is_target")}
                      for h in result["route_hops"]] or None}


def main():
    runs = {os.path.basename(p): p for p in sys.argv[1:]} or {n: os.path.join(HERE, f) for n, f in RUNS.items()}
    boxes_file = os.path.join(HERE, "case_boxes.json")
    boxes = json.load(open(boxes_file)) if os.path.exists(boxes_file) else {}
    referee, out = load_referee(), {}
    for name, path in runs.items():
        rows = []
        old = json.load(open(path))
        for result in old["cases"]:
            case = json.load(open(os.path.join(SCENARIO_DIR, result["case_id"] + ".json")))
            row = referee.score(case, saved_run(result, case, boxes))
            rows.append({**row, "old_outcome": result["outcome"]})
        out[name] = {"summary": summarize(rows), "old_summary": old["summary"], "cases": rows}

    print(f"{'run':18} {'real links':>12} {'precision':>10} {'recall':>8} {'correct':>9} {'wrong':>7} "
          f"{'missed':>8} {'false (neg)':>12}")
    for name, r in out.items():
        s = r["summary"]
        print(f"{name:18} {s['links_true']:>5} of {s['links_made']:<3} {s['link_precision'] or 0:>10.3f} "
              f"{s['link_recall'] or 0:>8.3f} {s['route_success']:>9} {s['wrong_routes']:>7} "
              f"{s['missed_routes']:>8} {s['false_routes_on_negatives']:>12}")
    for name, r in out.items():
        changed = [f"{c['case_id']}: {c['old_outcome']} -> {c['outcome']}"
                   for c in r["cases"] if c["outcome"] != c["old_outcome"]]
        print(f"\n{name}: {len(changed)} case(s) scored differently than before")
        for line in changed:
            print("   ", line)
    json.dump(out, open(os.path.join(BENCH_DIR, "results_rescored.json"), "w"), indent=1)
    print("\nSaved results_rescored.json")


if __name__ == "__main__":
    main()
