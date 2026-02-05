import os
from sam3_pipeline import Sam3Pipeline

IMAGES_DIR = "/home/stb/datasets/19"
OUTPUT_DIR = "pothole"
CLASSES = ["pothole"]

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_images_from_dir(images_dir: str):
    return sorted([
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith(VALID_EXTS)
    ])


if __name__ == "__main__":
    image_paths = load_images_from_dir(IMAGES_DIR)

    if not image_paths:
        raise RuntimeError(f"Nenhuma imagem encontrada em {IMAGES_DIR}")

    pipeline = Sam3Pipeline(
        output_dir=OUTPUT_DIR,
        checkpoint="sam3.pt",
        device=0,
    )

    pipeline.process_images(
        image_paths=image_paths,
        classes=CLASSES,
        save_original_if_detected=True,
    )

    print("Processamento de imagens concluído")
