"""
Do the trajectories in TRAJ_DIRS (build_world_objects.py) share ONE world coordinate frame?
The answer key depends on it: an object seen from two trajectories must get nearby positions.

Three checks:
  1. Start of each trajectory. If every trajectory starts at (0, 0, 0), the poses are probably
     relative to each trajectory's own start, NOT a shared world frame.
  2. trajectories_topdown.png: all paths drawn from above. In a shared frame they should overlap
     where the robots drove the same streets (they look like parts of one map).
  3. Closest views: for each pair of trajectories, the frames standing at nearly the same place
     and facing nearly the same way. The pictures are saved side by side in closest_views/.
     In a shared frame they should show the same scene.
  (4. After build_world_objects.py: if world_objects.json exists, objects seen from more than
     one trajectory are listed with the distance between their per-trajectory positions.)

    python check_trajectories.py        (uses BENCH_DIR like the other scripts)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from build_world_objects import (BENCH_DIR, TRAJ_DIRS, find_pngs, frame_number, load_poses,
                                 quat_to_matrix, traj_name)

CLOSE_M = 6.0            # "same place" for check 3
CLOSE_DEG = 45.0         # "facing the same way" for check 3


def heading(pose):
    forward = quat_to_matrix(*pose[3:7]) @ np.array([1.0, 0, 0])   # camera body x = forward (NED)
    return np.degrees(np.arctan2(forward[1], forward[0]))


def main():
    out_dir = os.path.join(BENCH_DIR, "closest_views")
    os.makedirs(out_dir, exist_ok=True)
    trajs = {traj_name(d): (d, load_poses(d)) for d in TRAJ_DIRS}

    print("1. Start of each trajectory (x, y, z in metres):")
    for t, (_, poses) in trajs.items():
        print(f"   {t:10} start {np.round(poses[0, :3], 2)}   {len(poses)} poses, "
              f"x {poses[:, 0].min():.0f}..{poses[:, 0].max():.0f}, y {poses[:, 1].min():.0f}..{poses[:, 1].max():.0f}")

    plt.figure(figsize=(8, 8))
    for t, (_, poses) in trajs.items():
        plt.plot(poses[:, 1], poses[:, 0], label=t)              # NED: y = east (right), x = north (up)
        plt.plot(poses[0, 1], poses[0, 0], "o")
    plt.axis("equal"); plt.legend(); plt.xlabel("east (m)"); plt.ylabel("north (m)")
    path = os.path.join(BENCH_DIR, "trajectories_topdown.png")
    plt.savefig(path, dpi=100)
    print(f"\n2. Saved {path} (dots = start points)")

    print(f"\n3. Closest views between trajectories (within {CLOSE_M} m and {CLOSE_DEG} deg):")
    names = list(trajs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa, pb = trajs[a][1], trajs[b][1]
            d = np.linalg.norm(pa[:, None, :3] - pb[None, :, :3], axis=2)
            best = None
            for ia, ib in zip(*np.where(d < CLOSE_M)):
                turn = abs((heading(pa[ia]) - heading(pb[ib]) + 180) % 360 - 180)
                if turn < CLOSE_DEG and (best is None or d[ia, ib] < best[2]):
                    best = (ia, ib, d[ia, ib], turn)
            if best is None:
                print(f"   {a} - {b}: never at the same place facing the same way (no overlap to check)")
                continue
            ia, ib, dist, turn = best
            imgs_a = {frame_number(p): p for p in find_pngs(trajs[a][0], "image_lcam_front")}
            imgs_b = {frame_number(p): p for p in find_pngs(trajs[b][0], "image_lcam_front")}
            if ia not in imgs_a or ib not in imgs_b:
                print(f"   {a} frame {ia} - {b} frame {ib}: {dist:.1f} m apart, {turn:.0f} deg (images not on disk)")
                continue
            pair = Image.new("RGB", (1280, 640))
            pair.paste(Image.open(imgs_a[ia]).convert("RGB"), (0, 0))
            pair.paste(Image.open(imgs_b[ib]).convert("RGB"), (640, 0))
            name = os.path.join(out_dir, f"{a}f{ia:04d}_vs_{b}f{ib:04d}.png")
            pair.save(name)
            print(f"   {a} frame {ia} - {b} frame {ib}: {dist:.1f} m apart, {turn:.0f} deg -> {name}")
            print("      These two pictures should show the same scene.")

    wo = os.path.join(BENCH_DIR, "world_objects.json")
    if os.path.exists(wo):
        W = json.load(open(wo))
        if "traj_dirs" in W:
            print("\n4. Objects seen from more than one trajectory "
                  "(distance between the trajectories' average positions for that object):")
            for o in W["objects"]:
                if len(o["trajs"]) < 2:
                    continue
                means = [np.mean([d["world_xyz"] for d in W["detections"]
                                  if d["object_uid"] == o["uid"] and d["traj"] == t], axis=0) for t in o["trajs"]]
                spread = max(np.linalg.norm(m1 - m2) for m1 in means for m2 in means)
                print(f"   {o['uid']:8} {o['label']:12} {o['trajs']}  spread {spread:.2f} m")


if __name__ == "__main__":
    main()
