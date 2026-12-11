import sys

import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForKeypointMatching

MODEL_ID = "ETH-CVG/lightglue_superpoint"
MIN_POINTS = 62
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForKeypointMatching.from_pretrained(MODEL_ID).to(device).eval()
print("LightGlue loaded on", device)

def find_matches(path_a, path_b):
    a = Image.open(path_a).convert("RGB")
    b = Image.open(path_b).convert("RGB")
    inputs = processor([[a, b]], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    sizes = [[(a.height, a.width), (b.height, b.width)]]
    result = processor.post_process_keypoint_matching(outputs, sizes, threshold=0.2)[0]
    points_a = result["keypoints0"].cpu().numpy().astype("float64")
    points_b = result["keypoints1"].cpu().numpy().astype("float64")
    return points_a, points_b

def count_good_points(points_a, points_b):
    if len(points_a) < 8:
        return 0
    try:
        F, mask = cv2.findFundamentalMat(points_a, points_b, cv2.USAC_MAGSAC, 1.5, 0.999, 5000)
    except cv2.error:
        return 0
    return 0 if mask is None else int(mask.sum())

if __name__ == "__main__":
    points_a, points_b = find_matches(sys.argv[1], sys.argv[2])
    good = count_good_points(points_a, points_b)
    print("raw matches:", len(points_a))
    print("good matches:", good)
    print("SAME PLACE" if good >= MIN_POINTS else "not confirmed as the same place")