import cv2
import av
import numpy as np
import streamlit as st
import mediapipe as mp
import onnxruntime as ort

from pathlib import Path
from urllib.request import urlretrieve
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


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
    "AI-powered real-time facial expression recognition."
)


# MODEL CONFIGURATION

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

FER_PATH = MODEL_DIR / "emotion-ferplus-8.onnx"

LANDMARK_PATH = MODEL_DIR / "face_landmarker.task"

FER_URL = (
    "https://huggingface.co/onnxmodelzoo/"
    "emotion-ferplus-8/resolve/main/"
    "emotion-ferplus-8.onnx"
)

LANDMARK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task"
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
    "Sad": (255, 100, 0),
    "Angry": (0, 0, 255),
    "Surprise": (0, 255, 255),
    "Fear": (180, 0, 180),
    "Disgust": (0, 150, 100)
}


# DOWNLOAD MODELS

def download_model(url, path):

    if not path.exists():

        temp_path = path.with_suffix(".tmp")

        urlretrieve(url, str(temp_path))

        temp_path.replace(path)


@st.cache_resource
def load_models():

    download_model(FER_URL, FER_PATH)

    download_model(
        LANDMARK_URL,
        LANDMARK_PATH
    )

    options = ort.SessionOptions()

    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    model = ort.InferenceSession(
        str(FER_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return model


try:

    fer_model = load_models()

except Exception as e:

    st.error(f"Model loading failed: {e}")

    st.stop()


# VIDEO PROCESSOR

class EmotionProcessor:

    def __init__(self):

        self.model = fer_model

        self.input_name = (
            self.model.get_inputs()[0].name
        )

        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(LANDMARK_PATH)
            ),
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5
        )

        self.landmarker = (
            vision.FaceLandmarker.create_from_options(
                options
            )
        )


    # FER+ PREDICTION

    def predict_fer(self, face):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(gray, (64, 64))

        data = gray.astype(np.float32)

        data = data.reshape(1, 1, 64, 64)

        output = self.model.run(
            None,
            {self.input_name: data}
        )[0]

        scores = np.asarray(output).reshape(-1).copy()

        # Exclude Contempt from predictions

        scores[7] = -np.inf

        return EMOTIONS[int(np.argmax(scores))]


    # FACIAL EXPRESSION RULES

    def detect_expression(self, blendshapes, prediction):

        values = {
            item.category_name: item.score
            for item in blendshapes
        }

        def get(name):

            return values.get(name, 0.0)

        def average(left, right):

            return (get(left) + get(right)) / 2


        # MOUTH FEATURES

        smile = average(
            "mouthSmileLeft",
            "mouthSmileRight"
        )

        frown = average(
            "mouthFrownLeft",
            "mouthFrownRight"
        )

        mouth_stretch = average(
            "mouthStretchLeft",
            "mouthStretchRight"
        )

        mouth_press = average(
            "mouthPressLeft",
            "mouthPressRight"
        )

        mouth_roll = get("mouthRollLower")

        jaw_open = get("jawOpen")


        # EYE FEATURES

        eye_wide = average(
            "eyeWideLeft",
            "eyeWideRight"
        )

        eye_squint = average(
            "eyeSquintLeft",
            "eyeSquintRight"
        )


        # EYEBROW FEATURES

        brow_down = average(
            "browDownLeft",
            "browDownRight"
        )

        brow_inner = get("browInnerUp")

        brow_outer = average(
            "browOuterUpLeft",
            "browOuterUpRight"
        )


        # NOSE AND UPPER LIP

        nose_sneer = max(
            get("noseSneerLeft"),
            get("noseSneerRight")
        )

        upper_lip = average(
            "mouthUpperUpLeft",
            "mouthUpperUpRight"
        )


        # DISGUST

        if (
            nose_sneer > 0.25
            and upper_lip > 0.18
            and smile < 0.35
        ):

            return "Disgust"


        # FEAR

        if (
            eye_wide > 0.25
            and mouth_stretch > 0.20
            and brow_inner > 0.18
            and smile < 0.30
        ):

            return "Fear"


        # SAD
        # Downward mouth corners or inward lips
        # combined with raised inner eyebrows.

        if (
            smile < 0.25
            and (
                frown > 0.22
                or mouth_roll > 0.25
                or mouth_press > 0.35
            )
            and brow_inner > 0.18
        ):

            return "Sad"


        # SURPRISE

        if (
            jaw_open > 0.35
            and (
                brow_outer > 0.25
                or eye_wide > 0.25
            )
            and mouth_stretch < 0.25
        ):

            return "Surprise"


        # ANGRY

        if (
            brow_down > 0.30
            and smile < 0.20
            and (
                mouth_press > 0.20
                or eye_squint > 0.20
            )
        ):

            return "Angry"


        # HAPPY

        if smile > 0.45:

            return "Happy"


        # SECONDARY DISGUST CHECK

        if (
            nose_sneer > 0.35
            and smile < 0.25
        ):

            return "Disgust"


        # SECONDARY SAD CHECK

        if (
            frown > 0.35
            and smile < 0.20
        ):

            return "Sad"


        # USE FER+ WHEN RULES DO NOT MATCH

        return prediction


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

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb)
        )

        result = self.landmarker.detect(mp_image)


        if result.face_landmarks:

            landmarks = result.face_landmarks[0]

            xs = [
                point.x * width
                for point in landmarks
            ]

            ys = [
                point.y * height
                for point in landmarks
            ]

            x1 = int(min(xs))
            y1 = int(min(ys))

            x2 = int(max(xs))
            y2 = int(max(ys))

            padding_x = int((x2 - x1) * 0.15)
            padding_y = int((y2 - y1) * 0.20)

            x1 = max(0, x1 - padding_x)
            y1 = max(0, y1 - padding_y)

            x2 = min(width, x2 + padding_x)
            y2 = min(height, y2 + padding_y)

            face = image[y1:y2, x1:x2]


            if face.size > 0:

                prediction = self.predict_fer(face)

                emotion = prediction

                if result.face_blendshapes:

                    emotion = self.detect_expression(
                        result.face_blendshapes[0],
                        prediction
                    )

                color = COLORS.get(
                    emotion,
                    (255, 255, 255)
                )

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    image,
                    emotion,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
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
    key="hybrid-emotion-detection",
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
😐 Neutral · 😊 Happy · 😢 Sad · 😠 Angry

😲 Surprise · 😨 Fear · 🤢 Disgust
""")

st.divider()

st.caption(
    "Powered by Python, MediaPipe, OpenCV, "
    "ONNX Runtime and Streamlit."
)

st.caption(
    "Recognizes visible facial expressions, "
    "not actual emotional states."
)
