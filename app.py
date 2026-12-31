
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"

import av
import cv2
import streamlit as st

from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Real-Time Emotion Detection",
    page_icon="🎭",
    layout="centered"
)


# ---------------------------------
# CUSTOM STYLING
# ---------------------------------

st.markdown("""
<style>

.block-container {
    max-width: 850px;
    padding-top: 2rem;
}

video {
    max-width: 550px !important;
    max-height: 420px !important;
    object-fit: contain !important;
    border-radius: 12px;
    display: block;
    margin: auto;
}

h1, h3 {
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# HEADER
# ---------------------------------

st.title("🎭 Real-Time Emotion Detection")

st.markdown(
    "<h3>AI-Powered Facial Expression Recognition</h3>",
    unsafe_allow_html=True
)

st.write(
    "An intelligent computer vision application "
    "that recognizes facial expressions in real time."
)

st.divider()


# ---------------------------------
# EMOTION COLORS
# ---------------------------------

COLORS = {
    "happy": (0, 255, 0),
    "sad": (255, 150, 0),
    "angry": (0, 0, 255),
    "surprise": (0, 255, 255),
    "fear": (255, 0, 255),
    "disgust": (0, 165, 255),
    "neutral": (0, 255, 0)
}


# ---------------------------------
# VIDEO PROCESSOR
# ---------------------------------

class EmotionProcessor:

    def __init__(self):

        self.frame_count = 0
        self.results = []


    def recv(self, frame):

        img = frame.to_ndarray(
            format="bgr24"
        )

        # Resize while preserving aspect ratio
        height, width = img.shape[:2]

        if width > 640:

            scale = 640 / width

            img = cv2.resize(
                img,
                (640, int(height * scale))
            )

        self.frame_count += 1


        # ---------------------------------
        # FACIAL EXPRESSION ANALYSIS
        # ---------------------------------

        # Analyze the first frame and every
        # fifth processed frame afterward

        if (
            self.frame_count == 1
            or self.frame_count % 5 == 0
        ):

            try:

                results = DeepFace.analyze(
                    img_path=img,
                    actions=["emotion"],
                    detector_backend="opencv",
                    enforce_detection=True,
                    align=True,
                    silent=True
                )

                self.results = results

            except Exception:

                self.results = []


        # ---------------------------------
        # DISPLAY DETECTED EXPRESSION
        # ---------------------------------

        for result in self.results:

            emotion = result["dominant_emotion"]

            region = result["region"]

            x = region["x"]
            y = region["y"]
            w = region["w"]
            h = region["h"]

            color = COLORS.get(
                emotion,
                (0, 255, 0)
            )

            # Face bounding box

            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Display expression without percentage

            label = emotion.capitalize()

            cv2.putText(
                img,
                label,
                (x, max(30, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                color,
                2,
                cv2.LINE_AA
            )


        # No face detected

        if not self.results:

            cv2.putText(
                img,
                "Detecting face...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


# ---------------------------------
# LIVE WEBCAM
# ---------------------------------

st.header("🎥 Live Emotion Detection")

st.info(
    "Click START and allow camera access "
    "to begin expression recognition."
)

webrtc_streamer(
    key="emotion-detection",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=EmotionProcessor,
    media_stream_constraints={
        "video": {
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 15}
        },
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


# ---------------------------------
# SUPPORTED EXPRESSIONS
# ---------------------------------

st.header("🧠 Supported Expressions")

col1, col2, col3, col4 = st.columns(4)

col1.write("😊 Happy")
col2.write("😢 Sad")
col3.write("😠 Angry")
col4.write("😲 Surprise")

col1.write("😨 Fear")
col2.write("🤢 Disgust")
col3.write("😐 Neutral")

st.divider()


# ---------------------------------
# ABOUT THE PROJECT
# ---------------------------------

st.header("📌 About the Project")

st.write(
    "Real-Time Emotion Detection is an AI-powered "
    "facial expression recognition application "
    "developed using Python, OpenCV, DeepFace "
    "and Streamlit."
)

st.warning(
    "Facial expression predictions may not reflect "
    "a person's actual emotional state. This "
    "application is intended for educational purposes."
)

st.divider()

st.caption(
    "Developed by Meghana | Artificial Intelligence "
    "• Deep Learning • Computer Vision"
)

