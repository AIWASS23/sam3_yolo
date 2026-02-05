from autodistill.detection import CaptionOntology

ontology = CaptionOntology({
    "pile of garbage bags or scattered trash on street": "lixo",
    "large accumulation of garbage on sidewalk or street": "aglomeracao_de_lixo",
    "pile of construction debris or rubble on street": "entulho",
    "tree trimmings, branches or leaves piled on street": "poda",
    "trash container or waste collector bin on sidewalk": "coletor",
    "handcart or small cart used to transport materials on street": "carrocinha",
})

labeler = AutoLabeler(
    image_dir="/home/stb/datasets/23",
    ontology=ontology,
    output_folder="teste_23",
    extension=".jpg",
    num_workers=8,  
)

dataset = labeler.label()
