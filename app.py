import streamlit as st
import cv2
import tempfile
import os
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load the trained YOLO model
model_path = "k_drone detection.pt"  # Update with your model path
model = YOLO(model_path)

st.set_page_config(page_title="Drone Detection", layout="centered")
st.title("🚁 Drone Detection Web App")

st.markdown("Upload an **Image** or **Video**, then click the button to detect drones!")

option = st.radio("Choose input type:", ("Image", "Video"))

# IMAGE HANDLING
if option == "Image":
    uploaded_image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    if uploaded_image is not None:
        img = Image.open(uploaded_image)
        st.image(img, caption="Uploaded Image", use_column_width=True)

        if st.button("🚀 Detect Drones in Image"):
            img_array = np.array(img)
            results = model.predict(img_array)
            result_img = results[0].plot()

            st.image(result_img, caption="Detection Result", use_column_width=True)

            # Save result to temp file for download
            result_pil = Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
            img_temp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
            result_pil.save(img_temp.name)

            with open(img_temp.name, "rb") as file:
                btn = st.download_button(
                    label="📥 Download Result Image",
                    data=file,
                    file_name="drone_detection_result.png",
                    mime="image/png"
                )

# VIDEO HANDLING
elif option == "Video":
    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "mov", "avi", "mkv"])
    if uploaded_video is not None:
        st.video(uploaded_video, format="video/mp4", start_time=0)

        if st.button("🚀 Detect Drones in Video"):
            # Save uploaded video to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())

            cap = cv2.VideoCapture(tfile.name)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_output.name, fourcc, fps, (width, height))

            stframe = st.empty()
            st.info("Processing video...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.predict(frame)
                result_frame = results[0].plot()
                out.write(result_frame)

                stframe.image(result_frame, channels="BGR", use_column_width=True)

            cap.release()
            out.release()

            st.success("🎉 Video Processing Complete!")
            st.video(temp_output.name)

            with open(temp_output.name, "rb") as file:
                st.download_button(
                    label="📥 Download Result Video",
                    data=file,
                    file_name="drone_detection_result.mp4",
                    mime="video/mp4"
                )
