"""
Check that each possible target really is what Grounding DINO called it.

Why: Grounding DINO sometimes gives a wrong name, and repeats the mistake from nearby frames
(a parked van called "mailbox", a porch called "chimney"). A case built on such a target can
never be solved: the robots' Qwen correctly says "no, that's not a mailbox".

What it does: for every possible target (same rule as make_scenarios.py), crop the object from
up to CROPS_PER_TARGET of its frames and ask Qwen "Is this a <label>?". The target is kept only
if at least half of its crops get a "yes". Results go to verified_targets.json, which
make_scenarios.py reads. A picture per target goes to verify_targets/ so you can eyeball it.

Needs the Qwen server (export BLIP2_URL and BLIP2_TOKEN first). Grounding DINO is not needed.
    python verify_targets.py
"""
import json
import os

from PIL import Image, ImageDraw

import model_clients
from build_world_objects import BENCH_DIR
from make_scenarios import candidate_targets

CROPS_PER_TARGET = 4
YES_MIN = 0.6        # a "yes" less sure than this counts as "no" (0.5 let a blurry row of trees pass as a street lamp)
PADDING = 0.15       # same padding RealPerceiver uses around a box


def crop(image_path, box):
    img = Image.open(image_path).convert("RGB")
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * PADDING, (y1 - y0) * PADDING
    return img.crop((max(0, x0 - px), max(0, y0 - py), min(img.width, x1 + px), min(img.height, y1 + py)))


def main():
    W = json.load(open(os.path.join(BENCH_DIR, "world_objects.json")))
    pic_dir = os.path.join(BENCH_DIR, "verify_targets")
    os.makedirs(pic_dir, exist_ok=True)
    results = {}
    for t in candidate_targets(W):
        dets = sorted((d for d in W["detections"] if d["object_uid"] == t["uid"]), key=lambda d: -d["score"])
        dets = dets[:CROPS_PER_TARGET]
        tiles, yes = [], 0
        for d in dets:
            c = crop(d["image"], d["box"])
            reply = model_clients.describe(c, question=f"Is this a {t['label']}?")
            said_yes = reply["text"].strip().lower().startswith("yes") and reply["confidence"] >= YES_MIN
            yes += said_yes
            tile = c.resize((200, 200))
            draw = ImageDraw.Draw(tile)
            draw.rectangle((0, 0, 200, 16), fill="black")
            draw.text((4, 2), f"{d['key']} {'YES' if said_yes else 'no'} ({reply['confidence']:.2f})",
                      fill="lime" if said_yes else "red")
            tiles.append(tile)
        verified = yes * 2 >= len(dets) and yes > 0
        results[t["uid"]] = {"label": t["label"], "asked": len(dets), "yes": yes, "verified": verified}
        strip = Image.new("RGB", (200 * len(tiles), 200), "white")
        for i, tile in enumerate(tiles):
            strip.paste(tile, (200 * i, 0))
        strip.save(os.path.join(pic_dir, f"{'OK' if verified else 'NO'}_{t['uid']}_{t['label'].replace(' ', '_')}.png"))
        print(f"{t['uid']:8} {t['label']:12} yes {yes}/{len(dets)}  -> {'kept' if verified else 'REMOVED'}")

    out = os.path.join(BENCH_DIR, "verified_targets.json")
    json.dump(results, open(out, "w"), indent=1)
    kept = sum(v["verified"] for v in results.values())
    print(f"\n{kept} of {len(results)} possible targets confirmed. Saved {out}; pictures in {pic_dir}/")
    print("Next: python make_scenarios.py")


if __name__ == "__main__":
    main()
