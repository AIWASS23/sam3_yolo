import os
import cv2
import multiprocessing
from multiprocessing import cpu_count
from typing import List
from tqdm import tqdm
import shutil


from autodistill.detection import CaptionOntology
from autodistill_grounding_dino import GroundingDINO

def check_image_worker(args):
    image_dir, filename, extension = args

    if not filename.lower().endswith(extension):
        return None

    path = os.path.join(image_dir, filename)
    img = cv2.imread(path)

    if img is None:
        return path

    return None

# Source: 
# https://www.mdpi.com/2076-3417/14/6/2232
# https://www.alphaxiv.org/overview/2506.02359v1
# https://www.kaggle.com/code/nasifajwad/auto-labelling-dataset-autodistill-groundedsam

# Define a Ontologia (Prompt do VLM : Nome da Classe no YOLO)
# Inicializa o modelo "Professor" (VLM)
# Executa a rotulagem automática. O Autodistill vai ler as imagens do 'input_folder' e criar o dataset formatado para YOLO.

class AutoLabelerDetection:
    def __init__(
        self,
        image_dir: str,
        ontology: CaptionOntology,
        output_folder: str = "labels",
        extension: str = ".jpeg",
        num_workers: int | None = None,
    ):
        self.image_dir = image_dir
        self.ontology = ontology
        self.output_folder = output_folder
        self.extension = extension.lower()
        self.num_workers = num_workers or cpu_count()

        self.model = None

    def _filter_valid_images(self) -> str:
        files = os.listdir(self.image_dir)

        project_root = os.getcwd()
        valid_dir = os.path.join(
            project_root,
            "datasets",
            "filtered_valid",
            os.path.basename(self.image_dir),
        )

        os.makedirs(valid_dir, exist_ok=True)

        existing = [
            f for f in os.listdir(valid_dir)
            if f.lower().endswith(self.extension)
        ]

        if existing:
            print(f"Usando imagens já processadas em: {valid_dir}")
            return valid_dir

        tasks = [
            (self.image_dir, f, self.extension)
            for f in files
        ]

        bad_images = set()

        with multiprocessing.Pool(processes=self.num_workers) as pool:
            for result in tqdm(
                pool.imap_unordered(check_image_worker, tasks),
                total=len(tasks),
            ):
                if result is not None:
                    bad_images.add(result)

        for f in files:
            if not f.lower().endswith(self.extension):
                continue

            src = os.path.join(self.image_dir, f)
            if src in bad_images:
                continue

            shutil.copy2(src, os.path.join(valid_dir, f))

        print(f"Imagens válidas copiadas: {len(files) - len(bad_images)}")
        print(f"Imagens ignoradas (corrompidas): {len(bad_images)}")
        print(f"Pasta persistente: {valid_dir}")

        return valid_dir


    def label(self):
        valid_image_dir = self._filter_valid_images()

        if self.model is None:
            self.model = GroundingDINO(
                ontology=self.ontology, 
                box_threshold=0.3, 
                text_threshold=0.5
            )

        dataset = self.model.label(
            input_folder=valid_image_dir,
            extension=self.extension,
            output_folder=self.output_folder,
        )

        return dataset

