import shutil
from pathlib import Path

BASE_DIR = Path("/home/stb/Área de trabalho/sam3_yolo/dia19")
OUT_DIR = Path("/home/stb/Área de trabalho/sam3_yolo/dia19_yolo")

IMG_EXTS = {".jpg", ".jpeg", ".png"}

images_out = OUT_DIR / "images"
labels_out = OUT_DIR / "labels"

images_out.mkdir(parents=True, exist_ok=True)
labels_out.mkdir(parents=True, exist_ok=True)

count = 0

# PARA CADA IMAGEM ORIGINAL, BUSCA O TXT CORRETO
for img in BASE_DIR.rglob("*"):
    if (
        img.suffix.lower() not in IMG_EXTS
        or "original" not in img.parts
        or "segmented" in img.parts
    ):
        continue

    image_name = img.stem

    # TXT deve estar no MESMO CONTEXTO 
    txt_candidates = list(img.parents[2].rglob(f"{image_name}.txt"))

    if not txt_candidates:
        continue

    # nome único
    rel = img.relative_to(BASE_DIR)
    safe_name = "__".join(rel.parts).replace(" ", "_")

    new_img = images_out / safe_name
    new_lbl = labels_out / (safe_name.rsplit(".", 1)[0] + ".txt")

    shutil.copy(img, new_img)

    # merge seguro
    all_lines = []
    for txt in txt_candidates:
        with open(txt) as f:
            all_lines.extend(l.strip() for l in f if l.strip())

    all_lines = list(dict.fromkeys(all_lines))

    with open(new_lbl, "w") as f:
        f.write("\n".join(all_lines))

    count += 1

print("DATASET YOLO CRIADO CORRETAMENTE")
print(f"Imagens válidas: {count}")
