
from pathlib import Path
from threading import Lock
from urllib.request import urlretrieve

import cv2
import av
import numpy as np
import streamlit as st
import mediapipe as mp
import onnxruntime as ort
import pandas as pd
import plotly.express as px

from streamlit_webrtc import webrtc_streamer, WebRtcMode
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# PAGE CONFIGURATION
# ==========================================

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
    border-radius: 12px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("😊 Real-Time Emotion Detection")

st.markdown(
    "AI-powered facial expression recognition "
    "and analytics platform."
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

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
    "https://storage.googleapis.com/"
    "mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/"
    "face_landmarker.task"
)


# ==========================================
# EMOTIONS
# ==========================================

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

SUPPORTED_EMOTIONS = EMOTIONS[:7]

EMOJIS = {
    "Neutral": "😐",
    "Happy": "😊",
    "Sad": "😢",
    "Angry": "😠",
    "Surprise": "😲",
    "Fear": "😨",
    "Disgust": "🤢"
}

COLORS = {
    "Neutral": (200, 200, 200),
    "Happy": (0, 255, 0),
    "Sad": (255, 100, 0),
    "Angry": (0, 0, 255),
    "Surprise": (0, 255, 255),
    "Fear": (180, 0, 180),
    "Disgust": (0, 150, 100)
}

CHART_COLORS = {
    "Neutral": "#94A3B8",
    "Happy": "#22C55E",
    "Sad": "#3B82F6",
    "Angry": "#EF4444",
    "Surprise": "#EAB308",
    "Fear": "#A855F7",
    "Disgust": "#14B8A6"
}


# ==========================================
# ANALYTICS MANAGER
# ==========================================

class AnalyticsManager:

    def __init__(self):

        self.lock = Lock()

        self.counts = {
            emotion: 0
            for emotion in SUPPORTED_EMOTIONS
        }

        self.transitions = 0
        self.previous_emotion = None

    def record(self, emotion):

        with self.lock:

            if emotion not in self.counts:
                return

            self.counts[emotion] += 1

            if (
                self.previous_emotion is not None
                and self.previous_emotion != emotion
            ):
                self.transitions += 1

            self.previous_emotion = emotion

    def clear_previous(self):

        with self.lock:
            self.previous_emotion = None

    def get_statistics(self):

        with self.lock:

            counts = self.counts.copy()

            total = sum(counts.values())

            dominant = (
                max(counts, key=counts.get)
                if total > 0
                else None
            )

            unique = sum(
                count > 0
                for count in counts.values()
            )

            return {
                "counts": counts,
                "total": total,
                "dominant": dominant,
                "unique": unique,
                "transitions": self.transitions
            }

    def reset(self):

        with self.lock:

            self.counts = {
                emotion: 0
                for emotion in SUPPORTED_EMOTIONS
            }

            self.transitions = 0
            self.previous_emotion = None


if "analytics_manager" not in st.session_state:

    st.session_state.analytics_manager = AnalyticsManager()

analytics = st.session_state.analytics_manager


# ==========================================
# DOWNLOAD MODELS
# ==========================================

def download_model(url, path):

    if not path.exists():

        temp_path = path.with_suffix(".tmp")

        urlretrieve(url, str(temp_path))

        temp_path.replace(path)


# ==========================================
# LOAD FER MODEL
# ==========================================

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

except Exception as error:

    st.error(f"Unable to load models: {error}")

    st.stop()


# ==========================================
# EMOTION PROCESSOR
# ==========================================

class EmotionProcessor:

    def __init__(self, analytics_manager):

        self.analytics = analytics_manager

        self.analytics.clear_previous()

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


    # ======================================
    # FER+ PREDICTION
    # ======================================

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

        scores = np.asarray(
            output
        ).reshape(-1).copy()

        # Disable Contempt

        scores[7] = -np.inf

        prediction = int(np.argmax(scores))

        return EMOTIONS[prediction]


    # ======================================
    # HYBRID FACIAL EXPRESSION DETECTION
    # ======================================

    def detect_expression(
        self,
        blendshapes,
        prediction
    ):

        values = {
            item.category_name: item.score
            for item in blendshapes
        }

        def get(name):

            return values.get(name, 0.0)

        def average(left, right):

            return (
                get(left) + get(right)
            ) / 2


        # ----------------------------------
        # FACIAL FEATURES
        # ----------------------------------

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

        eye_wide = average(
            "eyeWideLeft",
            "eyeWideRight"
        )

        eye_squint = average(
            "eyeSquintLeft",
            "eyeSquintRight"
        )

        brow_down = average(
            "browDownLeft",
            "browDownRight"
        )

        brow_inner = get("browInnerUp")

        brow_outer = average(
            "browOuterUpLeft",
            "browOuterUpRight"
        )

        nose_sneer = max(
            get("noseSneerLeft"),
            get("noseSneerRight")
        )

        upper_lip = average(
            "mouthUpperUpLeft",
            "mouthUpperUpRight"
        )


        # ----------------------------------
        # DISGUST
        # ----------------------------------

        if (
            nose_sneer > 0.25
            and upper_lip > 0.18
            and smile < 0.35
        ):

            return "Disgust"


        # ----------------------------------
        # FEAR
        # ----------------------------------

        if (
            eye_wide > 0.25
            and mouth_stretch > 0.20
            and brow_inner > 0.18
            and smile < 0.30
        ):

            return "Fear"


        # ----------------------------------
        # SAD - ENHANCED SENSITIVITY
        # ----------------------------------

        if (
            smile < 0.25
            and jaw_open < 0.35
            and (
                frown > 0.08

                or mouth_roll > 0.12

                or (
                    mouth_press > 0.18
                    and brow_inner > 0.08
                )

                or (
                    brow_inner > 0.20
                    and smile < 0.08
                )
            )
        ):

            return "Sad"


        # ----------------------------------
        # SURPRISE
        # ----------------------------------

        if (
            jaw_open > 0.35
            and (
                brow_outer > 0.25
                or eye_wide > 0.25
            )
            and mouth_stretch < 0.25
        ):

            return "Surprise"


        # ----------------------------------
        # ANGRY
        # ----------------------------------

        if (
            brow_down > 0.30
            and smile < 0.20
            and (
                mouth_press > 0.20
                or eye_squint > 0.20
            )
        ):

            return "Angry"


        # ----------------------------------
        # HAPPY
        # ----------------------------------

        if smile > 0.45:

            return "Happy"


        # ----------------------------------
        # SECONDARY DISGUST DETECTION
        # ----------------------------------

        if (
            nose_sneer > 0.35
            and smile < 0.25
        ):

            return "Disgust"


        # ----------------------------------
        # FER+ FALLBACK
        # ----------------------------------

        return prediction


    # ======================================
    # WEBCAM FRAME PROCESSING
    # ======================================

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
                (
                    640,
                    int(height * scale)
                )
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

        result = self.landmarker.detect(
            mp_image
        )


        # ----------------------------------
        # FACE DETECTED
        # ----------------------------------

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

            padding_x = int(
                (x2 - x1) * 0.15
            )

            padding_y = int(
                (y2 - y1) * 0.20
            )

            x1 = max(0, x1 - padding_x)
            y1 = max(0, y1 - padding_y)

            x2 = min(width, x2 + padding_x)
            y2 = min(height, y2 + padding_y)

            face = image[y1:y2, x1:x2]

            if face.size > 0:

                prediction = self.predict_fer(
                    face
                )

                emotion = prediction

                if result.face_blendshapes:

                    emotion = self.detect_expression(

                        result.face_blendshapes[0],

                        prediction

                    )

                self.analytics.record(emotion)

                color = COLORS.get(
                    emotion,
                    (255, 255, 255)
                )


                # FACE BOUNDING BOX

                cv2.rectangle(

                    image,

                    (x1, y1),

                    (x2, y2),

                    color,

                    2

                )


                # EXPRESSION LABEL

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

                self.analytics.clear_previous()


        # ----------------------------------
        # NO FACE DETECTED
        # ----------------------------------

        else:

            self.analytics.clear_previous()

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


# ==========================================
# APPLICATION TABS
# ==========================================

live_tab, dashboard_tab = st.tabs([

    "📷 Live Detection",

    "📊 Analytics Dashboard"

])


# ==========================================
# LIVE DETECTION TAB
# ==========================================

with live_tab:

    st.subheader(
        "Live Facial Expression Detection"
    )

    st.write(
        "Start your webcam to detect "
        "facial expressions in real time."
    )

    webrtc_streamer(

        key="hybrid-emotion-detection",

        mode=WebRtcMode.SENDRECV,

        video_processor_factory=lambda: (
            EmotionProcessor(analytics)
        ),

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

        async_processing=False

    )

    st.markdown("### Supported Expressions")

    st.markdown(
        "😐 Neutral · 😊 Happy · 😢 Sad · "
        "😠 Angry · 😲 Surprise · "
        "😨 Fear · 🤢 Disgust"
    )

    st.info(
        "Detected expressions are automatically "
        "recorded in the Analytics Dashboard."
    )


# ==========================================
# ANALYTICS DASHBOARD
# ==========================================

with dashboard_tab:

    st.subheader(
        "📊 Facial Expression Analytics"
    )

    st.write(
        "Explore the facial expressions "
        "detected during your current session."
    )

    refresh_col, reset_col = st.columns(2)

    with refresh_col:

        if st.button(
            "🔄 Refresh Dashboard",
            use_container_width=True
        ):

            st.rerun()

    with reset_col:

        if st.button(
            "🗑️ Reset Analytics",
            use_container_width=True
        ):

            analytics.reset()

            st.success(
                "Analytics reset successfully."
            )


    # --------------------------------------
    # GET STATISTICS
    # --------------------------------------

    stats = analytics.get_statistics()

    counts = stats["counts"]

    total = stats["total"]

    dominant = stats["dominant"]

    unique = stats["unique"]

    transitions = stats["transitions"]


    # --------------------------------------
    # DASHBOARD METRICS
    # --------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Predictions",
            f"{total:,}"
        )

    with col2:

        dominant_label = (

            f"{EMOJIS[dominant]} {dominant}"

            if dominant

            else "Not detected"

        )

        st.metric(
            "Dominant Expression",
            dominant_label
        )

    col3, col4 = st.columns(2)

    with col3:

        st.metric(
            "Unique Expressions",
            f"{unique}/7"
        )

    with col4:

        st.metric(
            "Expression Changes",
            transitions
        )


    # --------------------------------------
    # NO DATA
    # --------------------------------------

    if total == 0:

        st.info(
            "Start the webcam in Live Detection "
            "and refresh the dashboard to "
            "view your analytics."
        )


    # --------------------------------------
    # ANALYTICS VISUALIZATIONS
    # --------------------------------------

    else:

        df = pd.DataFrame({

            "Expression": list(counts.keys()),

            "Count": list(counts.values())

        })

        df = df.sort_values(

            by="Count",

            ascending=False

        ).reset_index(drop=True)

        active_df = df[df["Count"] > 0]


        # ----------------------------------
        # PIE CHART
        # ----------------------------------

        st.markdown(
            "### Expression Distribution"
        )

        pie_chart = px.pie(

            active_df,

            names="Expression",

            values="Count",

            color="Expression",

            color_discrete_map=CHART_COLORS,

            hole=0.45

        )

        pie_chart.update_traces(

            textinfo="label+value",

            hovertemplate=(
                "%{label}<br>"
                "Predictions: %{value}"
                "<extra></extra>"
            )

        )

        pie_chart.update_layout(

            showlegend=True,

            height=380,

            margin=dict(
                l=10,
                r=10,
                t=20,
                b=20
            )

        )

        st.plotly_chart(

            pie_chart,

            use_container_width=True

        )


        # ----------------------------------
        # BAR CHART
        # ----------------------------------

        st.markdown(
            "### Expression Frequency"
        )

        bar_chart = px.bar(

            df,

            x="Expression",

            y="Count",

            color="Expression",

            color_discrete_map=CHART_COLORS,

            text="Count"

        )

        bar_chart.update_traces(

            textposition="outside",

            cliponaxis=False

        )

        bar_chart.update_layout(

            showlegend=False,

            height=380,

            xaxis_title="Facial Expression",

            yaxis_title="Number of Predictions",

            margin=dict(
                l=10,
                r=10,
                t=30,
                b=20
            )

        )

        st.plotly_chart(

            bar_chart,

            use_container_width=True

        )


        # ----------------------------------
        # DETAILED STATISTICS
        # ----------------------------------

        st.markdown(
            "### Detailed Expression Statistics"
        )

        display_df = df.copy()

        display_df["Expression"] = (

            display_df["Expression"].apply(

                lambda emotion: (
                    f"{EMOJIS[emotion]} {emotion}"
                )

            )

        )

        st.dataframe(

            display_df,

            use_container_width=True,

            hide_index=True

        )


        # ----------------------------------
        # ANALYSIS INSIGHTS
        # ----------------------------------

        st.markdown(
            "### 💡 Analysis Insights"
        )

        st.success(

            f"{EMOJIS[dominant]} {dominant} "

            "was the most frequently detected "

            "facial expression."

        )

        st.write(
            f"**Total predictions:** {total:,}"
        )

        st.write(
            f"**Different expressions detected:** "
            f"{unique} out of 7"
        )

        st.write(
            f"**Expression changes:** {transitions}"
        )


        # ----------------------------------
        # EXPORT REPORT
        # ----------------------------------

        st.markdown(
            "### 📥 Export Analysis Report"
        )

        report_df = df.copy()

        report_df["Total Predictions"] = total

        report_df["Dominant Expression"] = dominant

        report_df["Unique Expressions"] = unique

        report_df["Expression Changes"] = transitions

        csv_data = report_df.to_csv(

            index=False

        ).encode("utf-8")

        st.download_button(

            label="📥 Download CSV Report",

            data=csv_data,

            file_name="expression_analysis.csv",

            mime="text/csv",

            use_container_width=True

        )

        st.caption(
            "Predictions are counted per processed "
            "video frame. Expression changes may "
            "include classification fluctuations."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Powered by Python · MediaPipe · OpenCV · "
    "ONNX Runtime · Pandas · Plotly · Streamlit"
)

st.caption(
    "This application classifies visible facial "
    "expressions rather than determining a "
    "person's actual emotional state."
)

