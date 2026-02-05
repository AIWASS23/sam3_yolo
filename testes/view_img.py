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


def visualize_yolo_folder(
    dataset_root: str | Path,
    window_name: str = "YOLO Dataset Viewer",
    max_width: int = 960,
    max_height: int = 540,
):
    """
    Visualiza imagens YOLO em dataset FLAT (sem train/val)

    Estrutura esperada:
        dataset_root/
            images/
            labels/
            classes.txt

    Controles:
        A  imagem anterior
        D  próxima imagem
        ESC sair
    """

    dataset_root = Path(dataset_root)

    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labels"
    classes_path = dataset_root / "classes.txt"

    if not images_dir.exists():
        raise FileNotFoundError("Pasta images/ não encontrada")

    if not labels_dir.exists():
        raise FileNotFoundError("Pasta labels/ não encontrada")

    if not classes_path.exists():
        raise FileNotFoundError("classes.txt não encontrado")

    with open(classes_path, "r", encoding="utf-8") as f:
        classes = [c.strip() for c in f if c.strip()]

    colors = generate_class_colors(len(classes))

    images = sorted(images_dir.glob("*.*"))
    if not images:
        raise RuntimeError("Nenhuma imagem encontrada")

    idx = 0
    total = len(images)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("🟢 Controles: [A] anterior | [D] próxima | [ESC] sair")

    while True:
        img_path = images[idx]
        label_path = labels_dir / f"{img_path.stem}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            idx = (idx + 1) % total
            continue

        h, w = img.shape[:2]

        # --------- BBOXES ---------
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue

                    cls, xc, yc, bw, bh = map(float, parts)
                    cls = int(cls)

                    if cls >= len(colors):
                        continue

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

                    label = classes[cls]
                    cv2.putText(
                        img,
                        label,
                        (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        colors[cls],
                        2,
                    )

        # --------- HEADER ---------
        header = f"[{idx + 1}/{total}] {img_path.name}"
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

        # --------- LEGEND ---------
        lx, ly = 10, 60
        for i, name in enumerate(classes):
            y = ly + i * 22
            cv2.rectangle(img, (lx, y - 12), (lx + 18, y + 6), colors[i], -1)
            cv2.putText(
                img,
                name,
                (lx + 30, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                1,
            )

        # --------- RESIZE ---------
        scale = min(max_width / w, max_height / h, 1.0)
        if scale < 1.0:
            img = cv2.resize(
                img,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )

        cv2.imshow(window_name, img)

        key = cv2.waitKey(0) & 0xFF
        if key == 27:          # ESC
            break
        elif key == ord("a"):  # anterior
            idx = (idx - 1) % total
        elif key == ord("d"):  # próxima
            idx = (idx + 1) % total

    cv2.destroyAllWindows()
