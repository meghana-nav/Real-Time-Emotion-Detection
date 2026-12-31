
import cv2
import av
import numpy as np
import onnxruntime as ort
import streamlit as st

from pathlib import Path
from urllib.request import urlretrieve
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
    "powered by the FER+ deep learning model."
)

st.divider()


# ---------------------------------
# MODEL CONFIGURATION
# ---------------------------------

MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/"
    "emotion-ferplus-8/resolve/main/"
    "emotion-ferplus-8.onnx"
)

MODEL_PATH = Path("emotion-ferplus-8.onnx")


# ---------------------------------
# LOAD FER+ MODEL
# ---------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        temp_path = MODEL_PATH.with_suffix(".tmp")

        urlretrieve(
            MODEL_URL,
            str(temp_path)
        )

        temp_path.replace(MODEL_PATH)

    options = ort.SessionOptions()

    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return session


try:

    with st.spinner("Loading FER+ AI model..."):

        model = load_model()

except Exception as error:

    st.error(
        "Unable to load the emotion recognition model."
    )

    st.exception(error)

    st.stop()


# ---------------------------------
# EMOTION LABELS
# Correct FER+ output order
# ---------------------------------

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
    "Neutral": (0, 255, 0),
    "Happy": (0, 255, 0),
    "Surprise": (0, 255, 255),
    "Sad": (255, 150, 0),
    "Angry": (0, 0, 255),
    "Disgust": (0, 165, 255),
    "Fear": (255, 0, 255),
    "Contempt": (255, 200, 100)
}


# ---------------------------------
# VIDEO PROCESSOR
# ---------------------------------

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


    def predict_emotion(self, face):

        # Resize to FER+ input dimensions

        face = cv2.resize(
            face,
            (64, 64),
            interpolation=cv2.INTER_AREA
        )

        # FER+ expects grayscale float32 input
        # using the original pixel intensity range

        face = face.astype(np.float32)

        face = face.reshape(
            1, 1, 64, 64
        )

        # Run ONNX model inference

        outputs = self.model.run(
            None,
            {self.input_name: face}
        )

        scores = outputs[0].reshape(-1)

        emotion_index = int(
            np.argmax(scores)
        )

        return EMOTIONS[emotion_index]


    def recv(self, frame):

        img = frame.to_ndarray(
            format="bgr24"
        )

        # Maintain a compact video resolution

        height, width = img.shape[:2]

        if width > 640:

            scale = 640 / width

            img = cv2.resize(
                img,
                (640, int(height * scale))
            )

        # Mirror webcam display

        img = cv2.flip(img, 1)

        # Convert to grayscale

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        # Enhance contrast for face detection only

        detection_gray = cv2.equalizeHist(gray)

        # Detect faces

        faces = self.face_detector.detectMultiScale(
            detection_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )


        # ---------------------------------
        # EXPRESSION CLASSIFICATION
        # ---------------------------------

        for (x, y, w, h) in faces:

            # Extract original grayscale face

            face = gray[
                y:y + h,
                x:x + w
            ]

            if face.size == 0:
                continue

            try:

                emotion = self.predict_emotion(
                    face
                )

            except Exception:

                emotion = "Unavailable"

            color = COLORS.get(
                emotion,
                (0, 255, 0)
            )

            # Draw face bounding box

            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Display expression name only

            cv2.putText(
                img,
                emotion,
                (x, max(30, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                color,
                2,
                cv2.LINE_AA
            )


        # No face detected

        if len(faces) == 0:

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
    "to begin facial expression recognition."
)

webrtc_streamer(
    key="ferplus-emotion-detection",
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
col1.write("😨 Fear")

col2.write("😢 Sad")
col2.write("🤢 Disgust")

col3.write("😠 Angry")
col3.write("😐 Neutral")

col4.write("😲 Surprise")
col4.write("😒 Contempt")

st.divider()


# ---------------------------------
# ABOUT THE PROJECT
# ---------------------------------

st.header("📌 About the Project")

st.write(
    "Real-Time Emotion Detection is an AI-powered "
    "facial expression recognition system developed "
    "using Python, OpenCV, FER+, ONNX Runtime "
    "and Streamlit."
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
