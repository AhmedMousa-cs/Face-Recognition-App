# Face Recognition App — Debi Hackathon

A modular face recognition application built with **Python**, **OpenCV**,
**face_recognition**, and **Streamlit**. It accesses your camera (or browser
webcam), detects faces, compares embeddings with a local database, and labels
each face with the person's name (or `Unknown`).

## ✨ Features

- 🎥 Real-time webcam face detection & recognition (Streamlit WebRTC + OpenCV desktop mode)
- 🧠 Embedding-based recognition using `face_recognition` (dlib ResNet)
- 💾 Pluggable database backend (JSON by default, easy to swap for SQLite)
- ➕ Enroll new people from the UI (upload image → stored as embedding)
- 🧪 Unit tests with `pytest`
- 🚀 CI/CD via GitHub Actions (lint + tests + Docker build)
- 🐳 Dockerfile for reproducible deployment
- ☁️ Deployable on **Streamlit Community Cloud**, **Hugging Face Spaces**, or any Docker host

## 🏗️ Architecture (modular)

```
.
├── app.py                  # Root Streamlit entrypoint (adds src/ to sys.path)
├── src/face_app/
│   ├── config.py           # Central configuration (env-driven)
│   ├── database.py         # Abstract DB + JSON implementation
│   ├── detector.py         # Face detection wrapper
│   ├── recognizer.py       # Embedding + matching logic
│   ├── enrollment.py       # Add new persons to the DB
│   ├── drawing.py          # Boundary boxes & labels (OpenCV)
│   ├── pipeline.py         # End-to-end: frame -> annotated frame
│   └── ui/
│       ├── streamlit_app.py   # Web UI (deployable)
│       └── desktop_app.py     # OpenCV desktop window
├── tests/                  # pytest unit tests
├── Dockerfile
└── requirements.txt
```

Each module has a single responsibility and is independently testable.

## 🚀 Quickstart

```bash
# 1. Install system deps (Linux/macOS) for dlib
sudo apt-get install -y cmake build-essential libgl1   # Ubuntu

# 2. Install Python deps + the local package
pip install -r requirements.txt
pip install -e .   # makes `python -m face_app...` work from any directory

# 3. Enroll people (place images in data/known/<Name>/*.jpg, then:)
python -m face_app.enrollment --images-dir data/known

# 4a. Run the Streamlit web app
streamlit run app.py

# 4b. OR run the desktop OpenCV app
python -m face_app.ui.desktop_app
```

> On Windows, install the equivalent build tools for dlib (Visual Studio Build
> Tools + CMake) or use the Docker image instead.

## 🐳 Docker

```bash
docker build -t face-app .
docker run -p 8501:8501 face-app
```

## ☁️ Deployment

### Streamlit Community Cloud

1. Push to GitHub.
2. Go to <https://share.streamlit.io> → **New app**.
3. Set the main file path to `app.py`.
4. `packages.txt` system dependencies are picked up automatically.

### Hugging Face Spaces

- Create a Space with **SDK: Docker** and push the repo; the included
  `Dockerfile` builds and serves the app.
- If you use the **Streamlit SDK**, set the app entrypoint to `app.py`.

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

## 🔁 CI/CD

`.github/workflows/ci.yml` runs on every push:

- Lint (`ruff`)
- Tests (`pytest`)
- Build Docker image

## 💾 Database format (`data/embeddings.json`)

```json
{
  "people": [
    {"name": "Alice", "embedding": [0.012, -0.043, ...]}
  ]
}
```

## 🔐 Privacy

`data/embeddings.json` and `data/known/` are ignored by Git. Do not commit
enrolled face embeddings or personal photos.

## 📄 License

MIT — see [LICENSE](LICENSE). Built for the Debi Hackathon, May 2026.
