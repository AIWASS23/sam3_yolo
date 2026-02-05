from video.sam3_pipenile_video import Sam3PipelineVideo


#VIDEO_PATH = "/home/stb/Área de trabalho/sam3_yolo/dataset/bedroom.mp4"
#OUTPUT_DIR="person"
#CLASSES = ["person"]

VIDEO_PATH = "/home/stb/Downloads/10.29.00-10.30.55[F][0@0][797]_ch1.mp4"
OUTPUT_DIR = "rotawise"
CLASSES = [
    "pothole",
    "garbage dumpster"
    #"rubble",
    #"garbage", 
    #"pruning", 
    #"road markings", 
    #"traffic signs"
]


if __name__ == "__main__":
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

    print("Processamento concluído")
