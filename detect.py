import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import os

# Load your pretrained YOLOv8 model
model = YOLO("k_drone detection.pt")  # Replace with correct path if needed


def detect_image(image_pil, conf=0.5):
    """
    Detect drones in an image (PIL format).

    Args:
        image_pil: PIL Image uploaded by the user
        conf: Confidence threshold (0.2 - 0.9 recommended)

    Returns:
        result_image (PIL): Image with detections drawn
        count (int): Number of drones detected
    """
    image_np = np.array(image_pil)
    results = model(image_np, conf=conf)

    # Annotate the image
    annotated_image = results[0].plot()  # This returns a numpy array (RGB)
    count = len(results[0].boxes)

    # Convert numpy array back to PIL Image
    result_image = Image.fromarray(annotated_image)
    return result_image, count


def detect_video(video_path, conf=0.5):
    """
    Detect drones in a video file.

    Args:
        video_path: Path to the uploaded video file
        conf: Confidence threshold

    Returns:
        output_path (str): Path to the annotated output video
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Failed to open video file.")

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Define output video path and writer
    output_path = "output_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB for YOLO
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run detection
        results = model(rgb_frame, conf=conf)

        # Annotate frame (YOLO returns RGB)
        annotated_frame = results[0].plot()

        # Convert back to BGR for OpenCV video writing
        bgr_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

        out.write(bgr_frame)

    cap.release()
    out.release()
    return output_path
