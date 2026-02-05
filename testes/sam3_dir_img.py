import os
import cv2
import shutil
from pathlib import Path
from sam3_pipeline import Sam3Pipeline

# ================= CONFIG =================

VIDEOS_DIR = "/home/stb/Downloads/dia 27-2/dia 27"
BASE_OUTPUT_DIR = "dia27-2"

CLASSES = ["pothole", "garbage dumpster"]
FRAMES_PER_FOLDER = 60
VALID_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")
VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# =========================================


def extract_frames_1fps(video_path, output_dir, frames_per_folder=60):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Erro ao abrir vídeo: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % fps == 0:
            folder_idx = saved_idx // frames_per_folder
            folder = Path(output_dir) / f"batch_{folder_idx:03d}"
            folder.mkdir(parents=True, exist_ok=True)

            out_path = folder / f"frame_{saved_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    print(f"   → {saved_idx} frames extraídos")


def load_images_from_dir(images_dir):
    return sorted(
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith(VALID_IMAGE_EXTS)
    )


def process_batches(frames_root, output_root, classes):
    pipeline = Sam3Pipeline(
        output_dir=output_root,
        checkpoint="sam3.pt",
        device=0,
    )

    for batch in sorted(os.listdir(frames_root)):
        batch_path = os.path.join(frames_root, batch)
        if not os.path.isdir(batch_path):
            continue

        image_paths = load_images_from_dir(batch_path)
        if not image_paths:
            continue

        print(f"   → SAM3 em {batch} ({len(image_paths)} imagens)")

        pipeline.process_images(
            image_paths=image_paths,
            classes=classes,
            save_original_if_detected=True,
        )


def cleanup_non_detected(frames_root, detected_originals_dir):
    if not os.path.exists(detected_originals_dir):
        shutil.rmtree(frames_root)
        print("   → nenhuma detecção, frames removidos")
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
            if name not in detected:
                os.remove(os.path.join(batch_path, img))
                removed += 1

    print(f"   → {removed} frames sem detecção removidos")


# ===================== MAIN =====================

if __name__ == "__main__":
    videos = sorted(
        f for f in os.listdir(VIDEOS_DIR)
        if f.lower().endswith(VALID_VIDEO_EXTS)
    )

    print(f"{len(videos)} vídeos encontrados\n")

    for video in videos:
        video_path = os.path.join(VIDEOS_DIR, video)
        video_name = video  # mantém .mp4 como você pediu

        print(f"[PROCESSANDO] {video_name}")

        frames_dir = Path("frames_tmp") / video_name
        output_dir = Path(BASE_OUTPUT_DIR) / video_name

        extract_frames_1fps(
            video_path=video_path,
            output_dir=frames_dir,
            frames_per_folder=FRAMES_PER_FOLDER,
        )

        process_batches(
            frames_root=frames_dir,
            output_root=output_dir,
            classes=CLASSES,
        )

        cleanup_non_detected(
            frames_root=frames_dir,
            detected_originals_dir=output_dir / "original" / CLASSES[0],
        )

        shutil.rmtree(frames_dir, ignore_errors=True)
        print(f"[FINALIZADO] {video_name}\n")

    print("✅ Todos os vídeos processados com sucesso")
