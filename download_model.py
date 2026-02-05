from huggingface_hub import hf_hub_download

caminho = hf_hub_download(
    repo_id="facebook/sam3",
    filename="sam3.pt"
)

print("Arquivo salvo em:", caminho)