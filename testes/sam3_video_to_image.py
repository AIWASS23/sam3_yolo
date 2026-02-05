import os
import cv2
import glob
import shutil
from pathlib import Path
from sam3_pipeline import Sam3Pipeline


VIDEO_PATH = "/home/stb/Downloads/dia 27-1/dia 27/14.28.00-14.36.00[F][0@0][13923]_ch1.mp4"
FRAMES_DIR = "frames"
OUTPUT_DIR = "dia27/14.28.00-14.36.00[F][0@0][13923]_ch1.mp4"

CLASSES = ["pothole"]

FRAMES_PER_FOLDER = 60
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")



def extract_frames_1fps(
    video_path: str,
    output_dir: str,
    frames_per_folder: int = 60,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Erro ao abrir o vídeo")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1 frame por segundo
        if frame_idx % fps == 0:
            folder_idx = saved_idx // frames_per_folder
            folder = Path(output_dir) / f"batch_{folder_idx:03d}"
            folder.mkdir(parents=True, exist_ok=True)

            out_path = folder / f"frame_{saved_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    print(f"[OK] {saved_idx} frames extraídos")


def load_images_from_dir(images_dir: str):
    return sorted([
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith(VALID_EXTS)
    ])


def process_batches(
    frames_root: str,
    output_root: str,
    classes: list[str],
):
    pipeline = Sam3Pipeline(
        output_dir=output_root,
        checkpoint="sam3.pt",
        device=0,
    )

    batches = sorted(os.listdir(frames_root))

    for batch in batches:
        batch_path = os.path.join(frames_root, batch)
        if not os.path.isdir(batch_path):
            continue

        image_paths = load_images_from_dir(batch_path)
        if not image_paths:
            continue

        print(f"[SAM3] Processando {batch} ({len(image_paths)} imagens)")

        pipeline.process_images(
            image_paths=image_paths,
            classes=classes,
            save_original_if_detected=True,
        )


def cleanup_non_detected(
    frames_root: str,
    detected_originals_dir: str,
):
    if not os.path.exists(detected_originals_dir):
        print("[WARN] Nenhuma detecção encontrada")
        shutil.rmtree(frames_root)
        return

    detected = {
        os.path.splitext(f)[0]
        for f in os.listdir(detected_originals_dir)
        if f.lower().endswith(".jpg")
    }

    removed = 0

    for batch in os.listdir(frames_root):
        batch_path = os.path.join(frames_root, batch)
        if not os.path.isdir(batch_path):
            continue

        for img in os.listdir(batch_path):
            name = os.path.splitext(img)[0]
            img_path = os.path.join(batch_path, img)

            if name not in detected:
                os.remove(img_path)
                removed += 1

    print(f"[CLEANUP] {removed} frames removidos (sem detecção)")



if __name__ == "__main__":
    print("[1/4] Extraindo frames do vídeo")
    extract_frames_1fps(
        video_path=VIDEO_PATH,
        output_dir=FRAMES_DIR,
        frames_per_folder=FRAMES_PER_FOLDER,
    )

    print("[2/4] Processando frames com SAM3")
    process_batches(
        frames_root=FRAMES_DIR,
        output_root=OUTPUT_DIR,
        classes=CLASSES,
    )

    print("[3/4] Removendo frames sem detecção")
    cleanup_non_detected(
        frames_root=FRAMES_DIR,
        detected_originals_dir=os.path.join(
            OUTPUT_DIR, "original", CLASSES[0]
        ),
    )

    print("[4/4] Pipeline finalizada com sucesso")
