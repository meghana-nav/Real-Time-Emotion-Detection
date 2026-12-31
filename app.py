import cv2
import av
import numpy as np
import onnxruntime as ort
import streamlit as st

from pathlib import Path
from urllib.request import urlretrieve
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
    max-width: 750px;
    padding-top: 2rem;
}
video {
    max-width: 550px !important;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("😊 Real-Time Emotion Detection")

st.write(
    "Detect facial expressions in real time "
    "using artificial intelligence and computer vision."
)


# MODEL CONFIGURATION

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

EMOTION_PATH = MODEL_DIR / "emotion-ferplus-8.onnx"
FACE_PATH = MODEL_DIR / "face_detection_yunet.onnx"

EMOTION_URL = (
    "https://huggingface.co/onnxmodelzoo/"
    "emotion-ferplus-8/resolve/main/"
    "emotion-ferplus-8.onnx"
)

FACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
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
    "Fear": (180, 0, 180),
    "Contempt": (255, 100, 255)
}


# DOWNLOAD MODELS

def download_model(url, path):

    if not path.exists():

        temp_path = path.with_suffix(".tmp")

        urlretrieve(url, str(temp_path))

        temp_path.replace(path)


@st.cache_resource
def load_models():

    download_model(EMOTION_URL, EMOTION_PATH)
    download_model(FACE_URL, FACE_PATH)

    options = ort.SessionOptions()

    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    model = ort.InferenceSession(
        str(EMOTION_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return model


try:

    emotion_model = load_models()

except Exception as e:

    st.error(f"Unable to load models: {e}")
    st.stop()


# VIDEO PROCESSOR

class EmotionProcessor:

    def __init__(self):

        self.model = emotion_model

        self.input_name = (
            self.model.get_inputs()[0].name
        )

        self.detector = cv2.FaceDetectorYN.create(
            str(FACE_PATH),
            "",
            (320, 320),
            0.75,
            0.3,
            5000
        )


    # FACE ALIGNMENT

    def align_face(self, frame, face):

        x, y, w, h = face[:4]

        eye1 = np.array(face[4:6])
        eye2 = np.array(face[6:8])

        if eye1[0] > eye2[0]:

            eye1, eye2 = eye2, eye1

        dx = eye2[0] - eye1[0]
        dy = eye2[1] - eye1[1]

        angle = np.degrees(np.arctan2(dy, dx))

        center = (
            float(x + w / 2),
            float(y + h / 2)
        )

        matrix = cv2.getRotationMatrix2D(
            center,
            float(angle),
            1.0
        )

        aligned = cv2.warpAffine(
            frame,
            matrix,
            (frame.shape[1], frame.shape[0]),
            borderMode=cv2.BORDER_REPLICATE
        )

        # Include forehead, cheeks and chin

        size = int(max(w, h) * 1.25)

        cx = int(x + w / 2)
        cy = int(y + h / 2 - h * 0.05)

        x1 = max(0, cx - size // 2)
        y1 = max(0, cy - size // 2)

        x2 = min(
            frame.shape[1],
            cx + size // 2
        )

        y2 = min(
            frame.shape[0],
            cy + size // 2
        )

        return aligned[y1:y2, x1:x2]


    # EXPRESSION PREDICTION

    def predict_emotion(self, face):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            (64, 64),
            interpolation=cv2.INTER_AREA
        )

        input_data = gray.astype(np.float32)

        input_data = input_data.reshape(
            1, 1, 64, 64
        )

        output = self.model.run(
            None,
            {self.input_name: input_data}
        )[0]

        scores = np.asarray(output).reshape(-1)

        emotion_index = int(np.argmax(scores))

        return EMOTIONS[emotion_index]


    # PROCESS WEBCAM FRAMES

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        image = cv2.flip(image, 1)

        height, width = image.shape[:2]

        if width > 640:

            scale = 640 / width

            image = cv2.resize(
                image,
                (640, int(height * scale))
            )

        height, width = image.shape[:2]

        self.detector.setInputSize(
            (width, height)
        )

        _, faces = self.detector.detect(image)

        if faces is not None:

            # Process the largest detected face

            face = max(
                faces,
                key=lambda f: f[2] * f[3]
            )

            x, y, w, h = map(int, face[:4])

            cropped_face = self.align_face(
                image,
                face
            )

            if cropped_face.size > 0:

                emotion = self.predict_emotion(
                    cropped_face
                )

                color = COLORS[emotion]

                cv2.rectangle(
                    image,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                text_y = max(25, y - 12)

                cv2.putText(
                    image,
                    emotion,
                    (max(0, x), text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    color,
                    2,
                    cv2.LINE_AA
                )

        else:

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
    key="improved-emotion-detection",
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

st.divider()

st.subheader("Supported Expressions")

st.markdown("""
😐 Neutral · 😊 Happy · 😲 Surprise · 😢 Sad

😠 Angry · 🤢 Disgust · 😨 Fear · 😒 Contempt
""")

st.divider()

st.caption(
    "Powered by Python, OpenCV, YuNet, "
    "ONNX Runtime and Streamlit."
)

st.caption(
    "Predictions represent visible facial expressions, "
    "not a person's actual emotional state."
)
