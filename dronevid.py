from ultralytics import YOLO

# Load your trained model
model = YOLO("k_drone detection.pt")  # Replace with actual model path

# Perform detection on video and save output
results = model.predict(
    source="dronevideo.mp4",      # path to input video
    save=True,                    # save the result video with boxes
    save_txt=False,               # set to True if you want label txt files
    save_conf=True,               # save confidence in txt if needed
    conf=0.4,                     # adjust confidence threshold if needed
    project="output",             # output directory
    name="drone_detected_video",  # subdirectory for output
    exist_ok=True                 # overwrite if already exists
)
