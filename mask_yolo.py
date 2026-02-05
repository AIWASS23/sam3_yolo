import os
import numpy as np
from PIL import Image
from scipy.ndimage import label

IMAGES_DIR = "/home/stb/datasets/pothole_crack_organized/images"
MASKS_DIR  = "/home/stb/datasets/pothole_crack_organized/masks"
LABELS_DIR = "/home/stb/datasets/pothole_crack_organized/labels"

CLASS_ID = 0  # pothole
MIN_PIXELS = 50  # ignora ruído pequeno

os.makedirs(LABELS_DIR, exist_ok=True)

def image_to_mask_name(img_name):
    base, _ = os.path.splitext(img_name)
    return base.replace("__images__", "__masks__") + ".png"

def get_bboxes_from_mask(mask_np):
    labeled, num = label(mask_np > 0)
    bboxes = []

    for i in range(1, num + 1):
        ys, xs = np.where(labeled == i)
        if len(xs) < MIN_PIXELS:
            continue

        bboxes.append((xs.min(), ys.min(), xs.max(), ys.max()))

    return bboxes

generated = 0

for img_name in os.listdir(IMAGES_DIR):
    if "__images__" not in img_name:
        continue

    img_path = os.path.join(IMAGES_DIR, img_name)
    mask_name = image_to_mask_name(img_name)
    mask_path = os.path.join(MASKS_DIR, mask_name)

    if not os.path.exists(mask_path):
        print(f"[SKIP] máscara não encontrada: {mask_name}")
        continue

    img = Image.open(img_path)
    w, h = img.size

    mask = Image.open(mask_path)
    if mask.size != img.size:
        mask = mask.resize((w, h), Image.NEAREST)

    mask_np = np.array(mask)
    if mask_np.ndim == 3:
        mask_np = mask_np.mean(axis=2)

    bboxes = get_bboxes_from_mask(mask_np)

    if len(bboxes) == 0:
        print(f"[SKIP] máscara vazia: {mask_name}")
        continue

    label_path = os.path.join(
        LABELS_DIR,
        os.path.splitext(img_name)[0] + ".txt"
    )

    with open(label_path, "w") as f:
        for x_min, y_min, x_max, y_max in bboxes:
            x_center = ((x_min + x_max) / 2) / w
            y_center = ((y_min + y_max) / 2) / h
            box_w = (x_max - x_min) / w
            box_h = (y_max - y_min) / h

            # clamp
            x_center = min(max(x_center, 0.0), 1.0)
            y_center = min(max(y_center, 0.0), 1.0)
            box_w = min(max(box_w, 0.0), 1.0)
            box_h = min(max(box_h, 0.0), 1.0)

            f.write(
                f"{CLASS_ID} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{box_w:.6f} "
                f"{box_h:.6f}\n"
            )

    generated += 1

print("\n==============================")
print("Imagens anotadas:", generated)
print("==============================")
