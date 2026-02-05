import os
import cv2
from typing import List
from ultralytics.models.sam import SAM3VideoSemanticPredictor

class Sam3Video:
    def __init__(
        self,
        checkpoint: str = "sam3.pt",
        conf: float = 0.5,
        imgsz: int = 644,
        device: str | int = 0,
    ):
        self.predictor = SAM3VideoSemanticPredictor(
            overrides=dict(
                model=checkpoint,
                conf=conf,
                imgsz=imgsz,
                device=device,
                task="segment",
                mode="predict",
                # ISSO REMOVE O BUG SO DEUS SABE O PQ
                save=True,        
                verbose=False,     
            )
        )

    def stream(self, video_path: str, classes: List[str]):
        """
        Generator seguro de Results (frame a frame)
        """
        return self.predictor(
            source=video_path,
            text=classes,
            stream=True,  
        )

class Sam3ExpoVideo:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save_frames_with_classes(self, results, target_classes: List[str]):
        class_dirs = {
            cls: os.path.join(self.output_dir, cls)
            for cls in target_classes
        }
        for d in class_dirs.values():
            os.makedirs(d, exist_ok=True)

        for idx, r in enumerate(results):
            if r.boxes is None or r.orig_img is None:
                continue

            if not hasattr(r, "names") or r.names is None:
                continue

            class_ids = r.boxes.cls.cpu().numpy()
            class_names = []

            for c in class_ids:
                c = int(c)
                if 0 <= c < len(r.names):
                    class_names.append(r.names[c])

            for cls in target_classes:
                if cls in class_names:
                    cv2.imwrite(
                        os.path.join(class_dirs[cls], f"{idx:06d}.jpg"),
                        r.orig_img,
                    )

class Sam3PipelineVideo:
    def __init__(
        self,
        output_dir: str,
        checkpoint: str = "sam3.pt",
        device: str | int = 0,
    ):
        self.model = Sam3Video(
            checkpoint=checkpoint,
            device=device,
        )
        self.exporter = Sam3ExpoVideo(output_dir)

    def process_video(
        self,
        video_path: str,
        classes: List[str],
        save_frames: bool = True,
    ):
        results = self.model.stream(video_path, classes)

        if save_frames:
            self.exporter.save_frames_with_classes(
                results=results,
                target_classes=classes,
            )


if __name__ == "__main__":
    VIDEO_PATH = "/home/stb/Downloads/11.10.15-11.18.00[F][0@0][839]_ch1.mp4"
    OUTPUT_DIR = "rotawise"
    CLASSES = [
        "pothole",
        #"garbage dumpster"
        #"rubble",
        #"garbage", 
        #"pruning", 
        #"road markings", 
        #"traffic signs"
    ]

    pipeline = Sam3PipelineVideo(
        output_dir=OUTPUT_DIR,
        checkpoint="sam3.pt",
        device=0,
    )

    pipeline.process_video(
        video_path=VIDEO_PATH,
        classes=CLASSES,
        save_frames=True,
    )

    print("Processamento concluído com segurança")
