import os
import json
import shutil
from PIL import Image

# ===== CONFIG =====
SRC_DATASET = "/home/stb/datasets/DatasetNinja"
OUT_DATASET = "/home/stb/datasets/DatasetNinja_yolo"

IMAGES_OUT = os.path.join(OUT_DATASET, "images")
LABELS_OUT = os.path.join(OUT_DATASET, "labels")

CLASS_MAP = {
    "pothole": 0
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG")

os.makedirs(IMAGES_OUT, exist_ok=True)
os.makedirs(LABELS_OUT, exist_ok=True)

def make_unique_name(rel_path, filename):
    safe_path = rel_path.replace(os.sep, "__")
    return f"{safe_path}__{filename}" if safe_path != "." else filename

converted = 0
skipped = 0
missing_img = 0

# ===== VARRE JSONs =====
for root, _, files in os.walk(SRC_DATASET):
    rel_path = os.path.relpath(root, SRC_DATASET)

    for file in files:
        if not file.endswith(".json"):
            continue

        json_path = os.path.join(root, file)

        with open(json_path, "r") as f:
            data = json.load(f)

        objects = data.get("objects", [])
        if not objects:
            skipped += 1
            continue  # imagem negativa

        # ===== NOME DA IMAGEM =====
        image_name = file.replace(".json", "")

        # tenta encontrar imagem na árvore
        image_path = None
        for r, _, fs in os.walk(SRC_DATASET):
            if image_name in fs:
                image_path = os.path.join(r, image_name)
                break

        if image_path is None:
            missing_img += 1
            continue

        img = Image.open(image_path)
        w, h = img.size

        new_image_name = make_unique_name(rel_path, image_name)
        img_dst = os.path.join(IMAGES_OUT, new_image_name)
        lbl_dst = os.path.join(
            LABELS_OUT,
            os.path.splitext(new_image_name)[0] + ".txt"
        )

        shutil.copy(image_path, img_dst)

        with open(lbl_dst, "w") as out:
            for obj in objects:
                if obj.get("geometryType") != "rectangle":
                    continue

                class_title = obj.get("classTitle")
                if class_title not in CLASS_MAP:
                    continue

                (x1, y1), (x2, y2) = obj["points"]["exterior"]

                x_min, x_max = sorted([x1, x2])
                y_min, y_max = sorted([y1, y2])

                x_center = ((x_min + x_max) / 2) / w
                y_center = ((y_min + y_max) / 2) / h
                box_w = (x_max - x_min) / w
                box_h = (y_max - y_min) / h

                out.write(
                    f"{CLASS_MAP[class_title]} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{box_w:.6f} "
                    f"{box_h:.6f}\n"
                )

        converted += 1

print("\n==============================")
print("Imagens convertidas:", converted)
print("Imagens negativas ignoradas:", skipped)
print("JSON sem imagem correspondente:", missing_img)
print("==============================")
