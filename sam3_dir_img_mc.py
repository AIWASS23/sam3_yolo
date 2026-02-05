import os
import shutil
from pathlib import Path
from sam3_pipeline import Sam3Pipeline

IMAGES_DIR = "/home/stb/datasets/buraco"
BASE_OUTPUT_DIR = "buracos_rotawise"
DEVICE = 0

CLASSES = ["pothole"]
BATCH_SIZE = 60

VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def split_images_into_batches(images_dir, tmp_root, batch_size=60):
    images = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith(VALID_IMAGE_EXTS)
    )

    print(f"{len(images)} imagens encontradas")

    batches = []
    for i in range(0, len(images), batch_size):
        batch_idx = i // batch_size
        batch_dir = tmp_root / f"batch_{batch_idx:03d}"
        batch_dir.mkdir(parents=True, exist_ok=True)

        for img in images[i:i + batch_size]:
            shutil.copy(
                Path(images_dir) / img,
                batch_dir / img
            )

        batches.append(batch_dir)

    return batches


def load_images_from_dir(images_dir):
    return sorted(
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith(VALID_IMAGE_EXTS)
    )


def process_batches(batches, output_root, classes):
    pipeline = Sam3Pipeline(
        output_dir=output_root,
        checkpoint="sam3.pt",
        device=DEVICE,
    )

    for batch_dir in batches:
        image_paths = load_images_from_dir(batch_dir)
        if not image_paths:
            continue

        print(f"   → SAM3 em {batch_dir.name} ({len(image_paths)} imagens)")

        pipeline.process_images(
            image_paths=image_paths,
            classes=classes,
            save_original_if_detected=True,
        )


def cleanup_non_detected(tmp_root, output_root, classes):
    """
    Remove imagens temporárias que não tiveram detecção em nenhuma classe
    """
    detected = set()

    for cls in classes:
        originals = output_root / "original" / cls
        if not originals.exists():
            continue

        detected |= {
            Path(f).stem
            for f in os.listdir(originals)
            if f.lower().endswith(".jpg")
        }

    if not detected:
        shutil.rmtree(tmp_root, ignore_errors=True)
        print("Nenhuma detecção encontrada")
        return

    removed = 0
    for batch in tmp_root.iterdir():
        if not batch.is_dir():
            continue

        for img in batch.iterdir():
            if img.stem not in detected:
                img.unlink()
                removed += 1

    print(f"🧹 {removed} imagens sem detecção removidas")


if __name__ == "__main__":
    tmp_batches_dir = Path("frames_tmp_images")
    tmp_batches_dir.mkdir(parents=True, exist_ok=True)

    print("Criando batches...")
    batches = split_images_into_batches(
        IMAGES_DIR,
        tmp_batches_dir,
        BATCH_SIZE,
    )

    output_dir = Path(BASE_OUTPUT_DIR)

    print(f"Processando classes: {CLASSES}")
    process_batches(
        batches=batches,
        output_root=output_dir,
        classes=CLASSES,
    )

    cleanup_non_detected(
        tmp_root=tmp_batches_dir,
        output_root=output_dir,
        classes=CLASSES,
    )

    shutil.rmtree(tmp_batches_dir, ignore_errors=True)

    print("PROCESSAMENTO FINALIZADO COM SUCESSO")
