from auto_labeling_detection import AutoLabelerDetection
from autodistill.detection import CaptionOntology

ontology = CaptionOntology({
    "accumulated and disordered garbage on the ground": "aglomeracao_de_lixo",
    "hand-pulled cart carrying recyclable materials.": "carrocinha",
    "public trash or container garbage bin placed on sidewalk or street.": "coletor",
    "construction debris and rubble": "entulho",
    "trash or garbage discarded on the ground": "lixo",
    "tree branches, logs, garden trimmings, cut vegetation and vegetation debris on the ground.": "poda"
})

labeler = AutoLabelerDetection(
    image_dir="/home/stb/datasets/23",
    ontology=ontology,
    output_folder="test_23_1",
    extension=".jpg",
    num_workers=8,  
)

dataset = labeler.label()
