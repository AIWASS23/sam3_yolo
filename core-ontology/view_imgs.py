import cv2
import numpy as np
from pathlib import Path


def generate_class_colors(num_classes: int):
    colors = []
    for i in range(num_classes):
        hue = int(180 * i / num_classes)
        color = np.zeros((1, 1, 3), dtype=np.uint8)
        color[0, 0] = (hue, 255, 255)
        bgr = cv2.cvtColor(color, cv2.COLOR_HSV2BGR)[0, 0]
        colors.append(tuple(int(c) for c in bgr))
    return colors


def visualize_yolo_dataset(
    dataset_root: str | Path,
    split: str = "train",
    window_name: str = "YOLO Dataset Viewer",
    max_width: int = 960,
    max_height: int = 540,
):
    """
    Estrutura esperada:

    root/
      train/
        image/
        label/
      valid/
        image/
        label/
      data.yaml
      classes.txt
    """

    dataset_root = Path(dataset_root)

    images_dir = dataset_root / split / "images"
    labels_dir = dataset_root / split / "labels"
    classes_path = dataset_root / "classes.txt"

    if not images_dir.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {labels_dir}")
    if not classes_path.exists():
        raise FileNotFoundError("classes.txt não encontrado")

    with open(classes_path, "r", encoding="utf-8") as f:
        classes = [c.strip() for c in f.readlines()]

    colors = generate_class_colors(len(classes))

    images = sorted(images_dir.glob("*.*"))
    if not images:
        raise RuntimeError("Nenhuma imagem encontrada")

    idx = 0
    total = len(images)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print(f"🟢 Split: {split}")
    print("Controles: [A] anterior | [D] próxima | [ESC] sair")

    while True:
        img_path = images[idx]
        label_path = labels_dir / f"{img_path.stem}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            idx = (idx + 1) % total
            continue

        h, w, _ = img.shape

        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue

                    cls, xc, yc, bw, bh = map(float, parts)
                    cls = int(cls)

                    x1 = int((xc - bw / 2) * w)
                    y1 = int((yc - bh / 2) * h)
                    x2 = int((xc + bw / 2) * w)
                    y2 = int((yc + bh / 2) * h)

                    cv2.rectangle(
                        img,
                        (x1, y1),
                        (x2, y2),
                        colors[cls],
                        2,
                    )

                    cv2.putText(
                        img,
                        classes[cls],
                        (x1, max(y1 - 6, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        colors[cls],
                        2,
                    )

        header = f"[{split}] {idx + 1}/{total} — {img_path.name}"
        cv2.rectangle(img, (0, 0), (w, 30), (0, 0, 0), -1)
        cv2.putText(
            img,
            header,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        scale = min(max_width / w, max_height / h, 1.0)
        if scale < 1.0:
            img = cv2.resize(
                img,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )

        cv2.imshow(window_name, img)

        key = cv2.waitKey(0) & 0xFF
        if key == 27:
            break
        elif key == ord("a"):
            idx = (idx - 1) % total
        elif key == ord("d"):
            idx = (idx + 1) % total

    cv2.destroyAllWindows()
