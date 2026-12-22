"""Streamlit web UI — deployable on Streamlit Cloud / HF Spaces / Docker."""
from __future__ import annotations
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

from face_app.config import settings
from face_app.database import JsonPersonDB
from face_app.enrollment import enroll_single
from face_app.pipeline import FacePipeline


st.set_page_config(page_title="Face Recognition — Debi Hackathon", page_icon="🧠", layout="wide")

# ---------- shared resources ----------
@st.cache_resource
def get_db() -> JsonPersonDB:
    return JsonPersonDB(settings.db_path)


@st.cache_resource
def get_pipeline(_db_signature: int) -> FacePipeline:
    return FacePipeline(get_db())


db = get_db()
pipeline = get_pipeline(len(db.all()))


# ---------- sidebar: enrollment ----------
st.sidebar.title("👤 Enrollment")
st.sidebar.caption("Add a new person to the recognition database.")

with st.sidebar.form("enroll", clear_on_submit=True):
    name = st.text_input("Name")
    files = st.file_uploader(
        "Upload 1–5 clear face photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )
    submitted = st.form_submit_button("Enroll", use_container_width=True)
    if submitted:
        if not name or not files:
            st.warning("Please provide a name and at least one image.")
        else:
            paths = []
            for f in files:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix)
                tmp.write(f.read())
                tmp.close()
                paths.append(Path(tmp.name))
            ok = enroll_single(name, paths, db)
            if ok:
                st.success(f"Enrolled {name}!")
                get_pipeline.clear()
                st.rerun()
            else:
                st.error("No face detected in the uploaded images.")

st.sidebar.divider()
st.sidebar.subheader("Known persons")
if db.all():
    for p in db.all():
        cols = st.sidebar.columns([3, 1])
        cols[0].write(f"• {p.name}")
        if cols[1].button("✕", key=f"rm-{p.name}"):
            db.remove(p.name)
            db.save()
            get_pipeline.clear()
            st.rerun()
else:
    st.sidebar.info("Database is empty. Enroll someone above.")


# ---------- main ----------
st.title("🧠 Real-time Face Recognition")
st.caption("Modular Python pipeline — OpenCV + face_recognition + Streamlit WebRTC.")

tab_live, tab_image = st.tabs(["📹 Live webcam", "🖼️ Image test"])

with tab_live:
    class Processor(VideoProcessorBase):
        def __init__(self) -> None:
            self.pipeline = pipeline
            self.frame_idx = 0
            self.last_recognitions = []

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img = frame.to_ndarray(format="bgr24")
            self.frame_idx += 1
            # Skip frames for performance
            if self.frame_idx % settings.frame_skip == 0:
                annotated, recs = self.pipeline.process(img)
                self.last_recognitions = recs
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")
            return frame

    webrtc_streamer(
        key="face-stream",
        video_processor_factory=Processor,
        rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
        media_stream_constraints={"video": True, "audio": False},
    )

with tab_image:
    test_file = st.file_uploader("Upload an image to test", type=["jpg", "jpeg", "png"], key="test")
    if test_file:
        data = np.frombuffer(test_file.read(), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        annotated, recs = pipeline.process(bgr)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)
        if recs:
            st.write({r.name: round(r.distance, 3) for r in recs})
        else:
            st.info("No faces detected.")
