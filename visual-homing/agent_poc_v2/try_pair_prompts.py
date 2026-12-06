"""
Try several "same object?" questions on the joined pictures one benchmark run saved, before running
all cases. The answer key (true/false per link) comes from run D's results, because the pair-check
run's own results only list the links that survived the check. Run D linked the same candidates.

    python try_pair_prompts.py case_019                        # pictures in pair_checks/case_019/
    python try_pair_prompts.py case_019 pair_checks_case019    # an archived run's pictures

For each saved picture it also makes two sanity checks:
  - SAME:    the left crop next to itself        -> the answer must be "yes"
  - SWAPPED: left and right exchanged            -> should give the same answer as the original
Needs BLIP2_URL / BLIP2_TOKEN (the Qwen server). Nothing in the agents changes.
"""
import glob
import json
import os
import sys

import numpy as np

import model_clients
from pair_check import side_by_side
from PIL import Image

QUESTIONS = {
    "current": "This image shows two photos side by side, taken by two different cameras. "
               "Is the {label} in the left photo the very same {label} as the one in the right photo "
               "(the same physical object, maybe seen from another angle), not just one that looks similar? "
               "Answer yes or no.",
    "plain": "Do the left photo and the right photo show the same {label}? Answer yes or no.",
    "two_cameras": "The left and right photos were taken by two robots standing in different places. "
                   "Are both robots looking at the same {label}? Answer yes or no.",
    "details": "Compare the {label} in the left photo with the {label} in the right photo: shape, colour, "
               "windows, roof and what is around it. Do they match? Answer yes or no.",
}


def split(joined):
    """Undo side_by_side(): find the white gap and return (left, right)."""
    a = np.asarray(joined.convert("L"))
    white = (a.min(axis=0) >= 235)                    # columns that are white from top to bottom
    cols = np.where(white)[0]
    middle = cols[(cols > 10) & (cols < a.shape[1] - 10)]
    if len(middle) == 0:
        raise ValueError("no white gap found")
    gap_start, gap_end = middle.min(), middle.max()
    return joined.crop((0, 0, gap_start, a.shape[0])), joined.crop((gap_end + 1, 0, a.shape[1], a.shape[0]))


def ask(img, question):
    r = model_clients.describe(img, question=question)
    yes = r["text"].strip().lower().startswith("yes")
    return f"{'YES' if yes else 'no '} {r['confidence']:.2f}", yes


ANSWER_KEY_FILES = ["results_nbhd_context_only.json", "benchmark_results.json"]


def load_truth(case_id):
    """(objA, objB) -> (is it really the same object, label), from every results file that has the case."""
    truth = {}
    for f in ANSWER_KEY_FILES:
        if not os.path.exists(f):
            continue
        for c in json.load(open(f))["cases"]:
            if c["case_id"] == case_id:
                for l in c["links"]:
                    a, b = l["objects"]
                    truth[(a, b)] = truth[(b, a)] = (l["true"], l["label"])
    return truth


def main(case_id, picture_dir="pair_checks"):
    truth = load_truth(case_id)
    pictures = sorted(glob.glob(os.path.join(picture_dir, case_id, "*.jpg")))
    pictures = [p for p in pictures if "_YES" in p or "_no" in p]
    score = {name: [0, 0] for name in QUESTIONS}      # correct answers on real pairs, on SAME checks
    n_real = 0

    for path in pictures:
        name = os.path.basename(path).rsplit("_", 1)[0]          # "<objA>_<objB>"
        a, b = name.split("_")
        real, label = truth.get((a, b), (None, "object"))
        n_real += real is not None
        joined = Image.open(path).convert("RGB")
        left, right = split(joined)
        print(f"\n{name}  [{label}]  answer key: {'SAME' if real else 'different' if real is False else '?'}")
        for qname, q in QUESTIONS.items():
            q = q.format(label=label)
            orig, yes = ask(joined, q)
            swapped, _ = ask(side_by_side(right, left), q)
            same, same_yes = ask(side_by_side(left, left), q)
            if real is not None:
                score[qname][0] += (yes == real)
            score[qname][1] += same_yes
            print(f"  {qname:12} original {orig}   swapped {swapped}   SAME-crop check {same}")

    print(f"\nScore per question (right answers on the {n_real} pairs with an answer key; 'yes' on the {len(pictures)} SAME checks):")
    for qname, (right, same) in score.items():
        print(f"  {qname:12} pairs {right}/{n_real}   SAME checks {same}/{len(pictures)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "case_019", *sys.argv[2:3])
