"""
Two-image verification: show Qwen two robots' crops side by side and ask "is this the same object?".

The words a robot reports ("white house made of wood") throw away the details that tell two
look-alike houses apart (roof, windows, porch). Looking at both pictures keeps them.

Qwen's /describe endpoint takes one image, so the two crops are joined into one picture:
left = the first robot's crop, right = the second robot's crop, with a white gap between.
"""
import io
import os

from PIL import Image

import model_clients

HEIGHT = 320      # both crops are scaled to this height, so neither one looks more important
MAX_WIDTH = 480   # a very wide crop (a row of houses) is squeezed to this width
GAP = 24          # white strip between the two pictures

QUESTION = ("This image shows two photos side by side, taken by two different cameras. "
            "Is the {label} in the left photo the very same {label} as the one in the right photo "
            "(the same physical object, maybe seen from another angle), not just one that looks similar? "
            "Answer yes or no.")


def to_image(jpeg_bytes):
    return Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")


def side_by_side(left, right):
    def fit(img):
        w = round(img.width * HEIGHT / img.height)
        return img.resize((min(w, MAX_WIDTH), HEIGHT))
    left, right = fit(left), fit(right)
    joined = Image.new("RGB", (left.width + GAP + right.width, HEIGHT), "white")
    joined.paste(left, (0, 0))
    joined.paste(right, (left.width + GAP, 0))
    return joined


def same_object(label, jpeg_a, jpeg_b, save_as=None):
    """Ask Qwen whether the two crops show the same physical object.
    Returns (said_yes, confidence of Qwen's answer).
    save_as: optional path without extension; the joined picture is saved there with the answer
    added to the name, e.g. pair_checks/case_003/A-obj-2_B-obj-1_YES0.83.jpg"""
    joined = side_by_side(to_image(jpeg_a), to_image(jpeg_b))
    reply = model_clients.describe(joined, question=QUESTION.format(label=label))
    said_yes = reply["text"].strip().lower().startswith("yes")
    if save_as:
        os.makedirs(os.path.dirname(save_as) or ".", exist_ok=True)
        joined.save(f"{save_as}_{'YES' if said_yes else 'no'}{reply['confidence']:.2f}.jpg")
    return said_yes, reply["confidence"]
