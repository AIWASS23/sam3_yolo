from autodistill.detection import CaptionOntology
from autodistill_yolov8 import YOLOv8
from autodistill_grounded_sam import GroundedSAM

# Source: 
# https://www.mdpi.com/2076-3417/14/6/2232
# https://www.alphaxiv.org/overview/2506.02359v1
# https://www.kaggle.com/code/nasifajwad/auto-labelling-dataset-autodistill-groundedsam

# Define a Ontologia (Prompt do VLM : Nome da Classe no YOLO)

ontology = CaptionOntology({
    # lixo 
    "pile of garbage bags or scattered trash on street": "lixo",
    # lixo espalhado / ponto viciado
    "large accumulation of garbage on sidewalk or street": "aglomeracao_de_lixo",
    # entulho de obra
    "pile of construction debris or rubble on street": "entulho",
    # poda urbana
    "tree trimmings, branches or leaves piled on street": "poda",
    # lixeira / coletor
    "trash container or waste collector bin on sidewalk": "coletor",
    # carroça / carrocinha
    "handcart or small cart used to transport materials on street": "carrocinha",
})

# Inicializa o modelo "Professor" (VLM)
base_model = GroundedSAM(ontology=ontology)

# Executa a rotulagem automática. O Autodistill vai ler as imagens 
# da 'input_folder' e criar o dataset formatado para YOLO.

dataset = base_model.label(
    input_folder="/home/stb/core-ontology/datasets/filtered_valid/test", 
    extension=".jpg", 
    output_folder="labels"
)