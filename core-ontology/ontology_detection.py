from autodistill_grounding_dino import GroundingDINO 
from autodistill.detection import CaptionOntology


ontology = CaptionOntology({
    "pile of garbage bags or scattered trash on street": "lixo",
    "large accumulation of garbage on sidewalk or street": "aglomeracao_de_lixo",
    "pile of construction debris or rubble on street": "entulho",
    "tree trimmings, branches or leaves piled on street": "poda",
    "trash container or waste collector bin on sidewalk": "coletor",
    "handcart or small cart used to transport materials on street": "carrocinha",
})

# Inicializa o Grounding DINO
# box_threshold: Define o quão confiante ele precisa estar (0.35 é um bom padrão)
# text_threshold: Define o quanto a imagem precisa bater com o texto
base_model = GroundingDINO(ontology=ontology, box_threshold=0.35)

# Executa a rotulagem
# O output agora será formatado automaticamente como YOLO (txt com coordenadas bbox)
dataset = base_model.label(
    input_folder="/home/stb/core-ontology/datasets/filtered_valid/test",
    extension=".jpg",
    output_folder="labels_deteccao"
)