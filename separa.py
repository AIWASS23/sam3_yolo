import os
import shutil
import csv

# ===== CONFIGURAÇÕES =====
SRC_DIR = "/home/stb/datasets/pothole-mix-v1.0-20220526/pothole-mix"
DST_DIR = "/home/stb/datasets/pothole-organized"

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
MASK_EXTS = (".png", ".bmp", ".tif", ".tiff")
MASK_DIR_HINTS = ["mask", "masks", "label", "labels", "gt"]

# ===== CRIA DIRETÓRIOS =====
IMAGES_DST = os.path.join(DST_DIR, "images")
MASKS_DST = os.path.join(DST_DIR, "masks")

os.makedirs(IMAGES_DST, exist_ok=True)
os.makedirs(MASKS_DST, exist_ok=True)

# ===== FUNÇÃO PARA NOME ÚNICO =====
def make_unique_name(root, filename):
    rel_path = os.path.relpath(root, SRC_DIR)
    safe_path = rel_path.replace(os.sep, "__")
    return f"{safe_path}__{filename}"

# ===== CSV DE MAPEAMENTO =====
csv_path = os.path.join(DST_DIR, "mapping.csv")
csv_rows = []

# ===== VARREDURA =====
for root, _, files in os.walk(SRC_DIR):
    root_lower = root.lower()
    is_mask_dir = any(hint in root_lower for hint in MASK_DIR_HINTS)

    for file in files:
        file_lower = file.lower()
        src_path = os.path.join(root, file)
        new_name = make_unique_name(root, file)

        # Máscaras
        if is_mask_dir and file_lower.endswith(MASK_EXTS):
            dst_path = os.path.join(MASKS_DST, new_name)
            shutil.copy(src_path, dst_path)
            csv_rows.append([src_path, dst_path, "mask"])

        # Imagens
        elif (not is_mask_dir) and file_lower.endswith(IMAGE_EXTS):
            dst_path = os.path.join(IMAGES_DST, new_name)
            shutil.copy(src_path, dst_path)
            csv_rows.append([src_path, dst_path, "image"])

# ===== SALVA CSV =====
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["original_path", "new_path", "type"])
    writer.writerows(csv_rows)

# ===== VALIDAÇÃO IMAGEM ↔ MÁSCARA =====
def stem(name):
    return os.path.splitext(name)[0]

imgs = {stem(f) for f in os.listdir(IMAGES_DST)}
msks = {stem(f) for f in os.listdir(MASKS_DST)}

print("Total imagens:", len(imgs))
print("Total máscaras:", len(msks))
print("Imagens sem máscara:", len(imgs - msks))
print("Máscaras sem imagem:", len(msks - imgs))

print("\nOrganização concluída com sucesso ✅")
print("CSV de mapeamento salvo em:", csv_path)
