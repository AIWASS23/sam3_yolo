from pathlib import Path
import shutil

SRC = Path("/home/stb/Área de trabalho/sam3_yolo/dia19_yolo")
DST = Path("buraco19")

BURACO_ID = "0"
IMG_EXTS = [".jpg", ".jpeg", ".png"]

images_out = DST / "images"
labels_out = DST / "labels"

images_out.mkdir(parents=True, exist_ok=True)
labels_out.mkdir(parents=True, exist_ok=True)

copied = 0
ignored = 0

for label_path in (SRC / "labels").rglob("*.txt"):
    with open(label_path) as f:
        lines = [l.strip() for l in f if l.strip()]

    # mantém somente buraco
    buraco_lines = [
        l for l in lines if l.split()[0] == BURACO_ID
    ]

    if not buraco_lines:
        ignored += 1
        continue

    # procura imagem correspondente (SEM split)
    img_path = None
    for ext in IMG_EXTS:
        candidate = SRC / "images" / f"{label_path.stem}{ext}"
        if candidate.exists():
            img_path = candidate
            break

    if img_path is None:
        print(f"⚠ imagem não encontrada: {label_path.stem}")
        ignored += 1
        continue

    shutil.copy(img_path, images_out / img_path.name)

    with open(labels_out / label_path.name, "w") as f:
        f.write("\n".join(buraco_lines))

    copied += 1

print("✅ DATASET BURACO GERADO COM SUCESSO")
print(f"📸 Imagens copiadas: {copied}")
print(f"🚫 Imagens ignoradas: {ignored}")
