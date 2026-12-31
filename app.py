
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"

import av
import cv2
import numpy as np
import streamlit as st

from deepface import DeepFace
from collections import deque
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
    max-width: 600px !important;
    max-height: 450px !important;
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
    "Explore facial expression recognition using "
    "Artificial Intelligence, Deep Learning and "
    "Computer Vision."
)

st.divider()


# ---------------------------------
# DETECTION SETTINGS
# ---------------------------------

detector = st.sidebar.selectbox(
    "Face Detection Model",
    ["opencv", "retinaface"],
    index=0
)

enhance_lighting = st.sidebar.checkbox(
    "Enhance image lighting",
    value=True
)

st.sidebar.info(
    "OpenCV is faster. RetinaFace may improve "
    "face detection but requires more resources."
)


# ---------------------------------
# EMOTION CATEGORIES
# ---------------------------------

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral"
]

COLORS = {
    "happy": (0, 255, 0),
    "sad": (255, 150, 0),
    "angry": (0, 0, 255),
    "surprise": (0, 255, 255),
    "fear": (255, 0, 255),
    "disgust": (0, 165, 255),
    "neutral": (220, 220, 220)
}


# ---------------------------------
# VIDEO PROCESSOR
# ---------------------------------

class EmotionProcessor:

    def __init__(self):

        self.frame_count = 0

        self.region = None

        self.history = deque(maxlen=3)

        self.scores = {}

        self.emotion = None

        self.confidence = 0

        self.detector = detector

        self.enhance_lighting = enhance_lighting

    def improve_lighting(self, img):

        lab = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2LAB
        )

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        l = clahe.apply(l)

        enhanced = cv2.merge((l, a, b))

        return cv2.cvtColor(
            enhanced,
            cv2.COLOR_LAB2BGR
        )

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

        # Analyze every 10th processed frame
        if self.frame_count % 10 == 0:

            try:

                analysis_img = img.copy()

                if self.enhance_lighting:

                    analysis_img = self.improve_lighting(
                        analysis_img
                    )

                results = DeepFace.analyze(
                    img_path=analysis_img,
                    actions=["emotion"],
                    detector_backend=self.detector,
                    enforce_detection=True,
                    align=True,
                    silent=True
                )

                # Select the largest detected face
                result = max(
                    results,
                    key=lambda r:
                    r["region"]["w"] *
                    r["region"]["h"]
                )

                self.region = result["region"]

                raw_scores = result["emotion"]

                self.history.append(raw_scores)

                # Smooth recent predictions
                self.scores = {
                    emotion: float(
                        np.mean([
                            item.get(emotion, 0)
                            for item in self.history
                        ])
                    )
                    for emotion in EMOTIONS
                }

                self.emotion = max(
                    self.scores,
                    key=self.scores.get
                )

                self.confidence = self.scores[
                    self.emotion
                ]

            except Exception:

                self.region = None

                self.emotion = None

                self.scores = {}

                self.history.clear()


        # ---------------------------------
        # FACE BOUNDING BOX
        # ---------------------------------

        if self.region and self.emotion:

            x = self.region["x"]
            y = self.region["y"]
            w = self.region["w"]
            h = self.region["h"]

            color = COLORS.get(
                self.emotion,
                (0, 255, 0)
            )

            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = (
                f"{self.emotion.capitalize()} "
                f"({self.confidence:.1f}%)"
            )

            cv2.putText(
                img,
                label,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )


            # ---------------------------------
            # EMOTION CONFIDENCE PANEL
            # ---------------------------------

            panel_width = 180

            panel_height = 190

            overlay = img.copy()

            cv2.rectangle(
                overlay,
                (5, 5),
                (panel_width, panel_height),
                (0, 0, 0),
                -1
            )

            img = cv2.addWeighted(
                overlay,
                0.65,
                img,
                0.35,
                0
            )

            cv2.putText(
                img,
                "Expression Scores",
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )

            for i, emotion in enumerate(EMOTIONS):

                score = self.scores.get(
                    emotion,
                    0
                )

                y_pos = 44 + i * 21

                cv2.putText(
                    img,
                    f"{emotion.capitalize()}: {score:.1f}%",
                    (12, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    COLORS[emotion],
                    1
                )

        else:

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
    "Click START and allow camera access. "
    "Keep your face visible in good lighting."
)

webrtc_streamer(
    key=f"emotion-detection-{detector}-{enhance_lighting}",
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
# SUPPORTED EMOTIONS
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
# ABOUT
# ---------------------------------

st.header("📌 About the Project")

st.write(
    "An AI-powered real-time facial expression "
    "recognition system developed using Python, "
    "OpenCV, DeepFace and Streamlit."
)

st.warning(
    "Predictions represent model classifications "
    "of visible facial expressions, not a person's "
    "actual emotional state. Confidence scores "
    "are not guaranteed measures of accuracy."
)

st.caption(
    "Developed by Meghana | Python • OpenCV • "
    "DeepFace • Streamlit"
)
