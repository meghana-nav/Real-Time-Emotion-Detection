
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"

import av
import cv2
import streamlit as st
from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, WebRtcMode

# Page configuration
st.set_page_config(
    page_title="Real-Time Emotion Detection",
    page_icon="🎭",
    layout="wide"
)

st.title("🎭 Real-Time Emotion Detection")
st.subheader("AI-Powered Facial Expression Recognition")

st.write(
    "Analyze facial expressions in real time using "
    "Artificial Intelligence and Computer Vision."
)

st.divider()


# Video processor
class EmotionProcessor:

    def __init__(self):
        self.frame_count = 0
        self.results = []

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1

        if self.frame_count % 15 == 0:

            try:
                self.results = DeepFace.analyze(
                    img_path=img,
                    actions=["emotion"],
                    enforce_detection=True,
                    detector_backend="opencv",
                    silent=True
                )

            except Exception:
                self.results = []

        for result in self.results:

            emotion = result["dominant_emotion"]
            confidence = result["emotion"][emotion]

            region = result["region"]

            x = region["x"]
            y = region["y"]
            w = region["w"]
            h = region["h"]

            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            label = f"{emotion.capitalize()} ({confidence:.1f}%)"

            cv2.putText(
                img,
                label,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        if not self.results:

            cv2.putText(
                img,
                "Detecting face...",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


# Webcam interface
st.header("🎥 Live Emotion Detection")

st.info(
    "Click START and allow camera access "
    "to begin facial expression analysis."
)

webrtc_streamer(
    key="emotion-detection",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=EmotionProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    },
    async_processing=True
)

st.divider()

# Emotion categories
st.header("🧠 Supported Expression Categories")

col1, col2, col3, col4 = st.columns(4)

col1.write("😊 Happy")
col2.write("😢 Sad")
col3.write("😠 Angry")
col4.write("😲 Surprise")

col1.write("😨 Fear")
col2.write("🤢 Disgust")
col3.write("😐 Neutral")

st.divider()

st.header("📌 About the Project")

st.write(
    "This application uses DeepFace, OpenCV and "
    "deep learning to classify visible facial "
    "expressions from live webcam feeds."
)

st.warning(
    "Facial expressions do not necessarily represent "
    "a person's actual emotional state. This application "
    "is intended for educational purposes only."
)

st.caption(
    "Developed by Meghana | Python • OpenCV • "
    "DeepFace • Streamlit"
)

