
from pathlib import Path
from urllib.request import urlretrieve
import math

import av
import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st

from streamlit_webrtc import webrtc_streamer, WebRtcMode


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Real-Time Emotion Detection",
    page_icon="😊",
    layout="centered"
)

st.markdown("""
<style>
.block-container {
    max-width: 850px;
    padding-top: 2rem;
}

video {
    max-width: 550px !important;
    max-height: 420px !important;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# HEADER

st.title("😊 Real-Time Emotion Detection")

st.write(
    "AI-powered facial expression recognition "
    "using computer vision and deep learning."
)


# MODEL CONFIGURATION

MODEL_PATH = Path("emotion-ferplus-8.onnx")

MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/"
    "emotion-ferplus-8/resolve/main/"
    "emotion-ferplus-8.onnx"
)

EMOTIONS = [
    "Neutral",
    "Happy",
    "Surprise",
    "Sad",
    "Angry",
    "Disgust",
    "Fear",
    "Contempt"
]

COLORS = {
    "Neutral": (200, 200, 200),
    "Happy": (0, 255, 0),
    "Surprise": (0, 255, 255),
    "Sad": (255, 100, 0),
    "Angry": (0, 0, 255),
    "Disgust": (0, 150, 100),
    "Fear": (255, 0, 255),
    "Contempt": (180, 100, 255)
}


# LOAD MODEL

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        temp_path = MODEL_PATH.with_suffix(".tmp")

        urlretrieve(MODEL_URL, str(temp_path))

        temp_path.replace(MODEL_PATH)

    options = ort.SessionOptions()

    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    return ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )


model = load_model()


# EMOTION PROCESSOR

class EmotionProcessor:

    def __init__(self):

        self.model = model

        self.input_name = (
            self.model.get_inputs()[0].name
        )

        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        self.eye_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_eye_tree_eyeglasses.xml"
        )

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )


    # FACE ALIGNMENT

    def align_face(self, face):

        height, width = face.shape

        upper_face = face[:int(height * 0.60), :]

        enhanced = self.clahe.apply(upper_face)

        eyes = self.eye_detector.detectMultiScale(
            enhanced,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(12, 12)
        )

        if len(eyes) < 2:
            return face

        centers = []

        for ex, ey, ew, eh in eyes:

            centers.append((
                ex + ew / 2,
                ey + eh / 2
            ))

        left_candidates = [
            p for p in centers
            if p[0] < width / 2
        ]

        right_candidates = [
            p for p in centers
            if p[0] >= width / 2
        ]

        if not left_candidates or not right_candidates:
            return face

        left_eye = min(
            left_candidates,
            key=lambda p: p[1]
        )

        right_eye = min(
            right_candidates,
            key=lambda p: p[1]
        )

        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]

        if dx < width * 0.25:
            return face

        angle = math.degrees(
            math.atan2(dy, dx)
        )

        if abs(angle) > 25:
            return face

        center = (
            width / 2,
            height / 2
        )

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0
        )

        aligned = cv2.warpAffine(
            face,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

        return aligned


    # EMOTION PREDICTION

    def predict_emotion(self, face):

        if face.size == 0:
            return "Neutral"

        face = self.align_face(face)

        face = cv2.resize(
            face,
            (64, 64),
            interpolation=cv2.INTER_AREA
        )

        face = face.astype(np.float32)

        face = face.reshape(1, 1, 64, 64)

        predictions = self.model.run(
            None,
            {self.input_name: face}
        )[0]

        emotion_index = int(
            np.argmax(predictions)
        )

        return EMOTIONS[emotion_index]


    # PROCESS VIDEO FRAME

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        height, width = image.shape[:2]

        if width > 640:

            scale = 640 / width

            image = cv2.resize(
                image,
                (640, int(height * scale))
            )

        image = cv2.flip(image, 1)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        enhanced_gray = self.clahe.apply(gray)

        faces = self.face_detector.detectMultiScale(
            enhanced_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        frame_height, frame_width = gray.shape

        for x, y, w, h in faces:

            # Add padding around face

            padding_x = int(w * 0.12)
            padding_y = int(h * 0.12)

            x1 = max(0, x - padding_x)
            y1 = max(0, y - padding_y)

            x2 = min(
                frame_width,
                x + w + padding_x
            )

            y2 = min(
                frame_height,
                y + h + padding_y
            )

            face = gray[y1:y2, x1:x2]

            emotion = self.predict_emotion(face)

            color = COLORS.get(
                emotion,
                (0, 255, 0)
            )

            # Draw bounding box

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Draw emotion label

            cv2.putText(
                image,
                emotion,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA
            )

        if len(faces) == 0:

            cv2.putText(
                image,
                "Detecting face...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# WEBCAM

webrtc_streamer(
    key="emotion-detection",
    mode=WebRtcMode.SENDRECV,

    video_processor_factory=EmotionProcessor,

    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    },

    media_stream_constraints={
        "video": {
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 15}
        },
        "audio": False
    },

    async_processing=True
)


# SUPPORTED EXPRESSIONS

st.markdown("### Supported Expressions")

st.write(
    "😐 Neutral · 😊 Happy · 😲 Surprise · "
    "😢 Sad · 😠 Angry · 🤢 Disgust · "
    "😨 Fear · 😏 Contempt"
)

st.divider()

st.markdown("### About")

st.write(
    "This application uses the FER+ deep learning "
    "model, OpenCV and ONNX Runtime to recognize "
    "facial expressions in real time."
)

st.caption(
    "Predictions represent visible facial expressions "
    "and may not reflect a person's actual emotions."
)

st.warning(
    "The application classifies visible facial "
    "expressions. Predictions may not represent "
    "a person's actual emotional state."
)

st.divider()

st.caption(
    "Developed by Meghana | Artificial Intelligence "
    "• Deep Learning • Computer Vision"
)
