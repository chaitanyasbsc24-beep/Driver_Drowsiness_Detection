
from pathlib import Path
from functools import partial
import threading
import time

import av
import cv2
import streamlit as st
import tensorflow as tf

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
)

from src.drowsiness_detector import DrowsinessMonitor, process_frame
from src.eye_detection import load_cascades

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "drowsiness_model.keras"
ALERT_PATH = ROOT / "assets" / "alert.wav"


st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)


@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model(
        MODEL_PATH, compile=False
    )
    face_cascade, eye_cascade = load_cascades()
    return model, face_cascade, eye_cascade


class RealtimeProcessor(VideoProcessorBase):

    def __init__(
        self, model, face_cascade, eye_cascade, threshold
    ):
        self.model = model
        self.face_cascade = face_cascade
        self.eye_cascade = eye_cascade

        self.monitor = DrowsinessMonitor(threshold)

        self.lock = threading.Lock()
        self.status = "WAITING FOR CAMERA"
        self.duration = 0.0
        self.alert_count = 0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        annotated, status = process_frame(
            image,
            self.model,
            self.face_cascade,
            self.eye_cascade,
            self.monitor,
            alert=None
        )

        duration = 0.0

        if self.monitor.closed_since is not None:
            duration = time.monotonic() - self.monitor.closed_since

        with self.lock:
            self.alert_count = self.monitor.alert_count
            self.status = status
            self.duration = duration

        return av.VideoFrame.from_ndarray(
            annotated, format="bgr24"
        )

    def get_state(self):
        with self.lock:
            return (
                self.status,
                self.duration,
                self.alert_count
            )


st.title("🚗 Driver Drowsiness Detection")
st.caption(
    "Real-time eye monitoring using CNN and OpenCV"
)

st.sidebar.header("Settings")

threshold = st.sidebar.slider(
    "Drowsiness threshold (seconds)",
    1.0, 5.0, 2.0, 0.5
)

st.sidebar.info(
    "An alert starts after the selected closure duration, "
    "then repeats every 2 seconds until the eyes reopen."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found in models/")
    st.stop()

try:
    model, face_cascade, eye_cascade = load_resources()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

st.subheader("Live Webcam Monitoring")

ctx = webrtc_streamer(
    key="driver-drowsiness",
    video_processor_factory=partial(
        RealtimeProcessor,
        model=model,
        face_cascade=face_cascade,
        eye_cascade=eye_cascade,
        threshold=threshold
    ),
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    }
)

status_area = st.empty()
duration_area = st.empty()
alert_area = st.empty()


@st.fragment(run_every=0.5)
def update_status():

    if not ctx.state.playing or ctx.video_processor is None:
        status_area.info("Start the camera to begin monitoring.")
        duration_area.empty()
        return

    status, duration, alert_count = (
        ctx.video_processor.get_state()
    )

    if status == "DROWSINESS DETECTED":
        status_area.error("🚨 DROWSINESS ALERT!")
    elif status == "EYES CLOSED":
        status_area.warning("⚠️ Eyes closed")
    elif status == "NO EYES DETECTED":
        status_area.warning("Eyes not detected")
    else:
        status_area.success("✅ NORMAL - Driver alert")

    duration_area.metric(
        "Continuous eye closure",
        f"{duration:.1f} seconds"
    )

    if "last_alert_count" not in st.session_state:
        st.session_state.last_alert_count = 0

    processor_id = id(ctx.video_processor)
    if st.session_state.get("alert_processor_id") != processor_id:
        st.session_state.alert_processor_id = processor_id
        st.session_state.last_alert_count = 0

    if alert_count > st.session_state.last_alert_count:
        st.session_state.last_alert_count = alert_count

        if ALERT_PATH.exists():
            st.audio(
                ALERT_PATH.read_bytes(),
                format="audio/wav",
                autoplay=True
            )


update_status()

st.divider()

st.caption(
   "...."
)
