# 👁️ Blind Assistance System (Multimodal VLM)

AI-powered real-time visual assistance system for visually impaired users.

This repository combines:

🖥 Desktop CLI Environment Scanner

🌐 Web-Based Obstacle Detection App

🧠 Qwen2-VL-2B-Instruct Vision-Language Model

🔊 Audio guidance (Text-to-Speech)

☁ Optional Supabase logging backend

## 🚀 System Overview

The system captures live webcam frames and uses a multimodal Vision-Language Model to:

- Detect obstacles
- Describe surroundings
- Extract visible text (shops, signs, bus numbers)
- Provide directional guidance (left/right/ahead/behind)
- Convert output to speech

## 🏗 Architecture

```
                ┌───────────────────────────┐
                │        Webcam Input        │
                └─────────────┬─────────────┘
                              ↓
                ┌───────────────────────────┐
                │   Qwen2-VL-2B-Instruct     │
                │  (Vision + Language Model) │
                └─────────────┬─────────────┘
                              ↓
        ┌─────────────────────┴─────────────────────┐
        ↓                                           ↓
Desktop CLI Mode                            Web App Mode (Flask)
(py app)                                     (browser interface)
        ↓                                           ↓
pyttsx3 TTS                               Browser TTS + Supabase
```

## 📂 Project Structure

```
blind-assistance/
│
├── app.py                  # Flask web app
├── environment_scan.py     # CLI scanner
├── model.py                # Model loading & inference logic
├── templates/              # HTML templates (Flask)
├── requirements.txt
├── .gitignore
└── README.md
```

## 🧠 Model

**Qwen/Qwen2-VL-2B-Instruct**

- Loaded via HuggingFace Transformers
- Supports GPU (CUDA) and CPU
- FP16 inference on GPU for memory efficiency

**Approximate Requirements:**

- 6GB VRAM (GPU mode)
- 8–16GB RAM (CPU mode slower)

## ⚙ Installation

### 1️⃣ Clone

```bash
git clone https://github.com/Avvud/YAH-VLM.git
cd blind-assistance
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

## 🖥 Mode 1 — Desktop CLI Scanner

**Run:**

```bash
python environment_scan.py
```

**Controls:**

| Key    | Action     |
|--------|------------|
| SPACE  | Scan scene |
| Q      | Quit       |

**Features:**

- Two-sentence structured descriptions
- Directional navigation hints
- Local text-to-speech via pyttsx3

## 🌐 Mode 2 — Web App (Flask)

**Run:**

```bash
python app.py
```

**Open:**

http://localhost:5000

**Features:**

- Live video stream
- Manual scan
- Auto-scan mode
- Obstacle detection
- Audio playback
- Optional Supabase logging

## 🧾 Dependencies

**Core:**

- torch
- transformers
- opencv-python
- pillow

**Web:**

- flask
- supabase

**Audio:**

- pyttsx3

## 🔐 Configuration

If using Supabase:

Update credentials in `app.py`:

- SUPABASE_URL
- SUPABASE_KEY

**Do NOT commit .env with real keys.**

## ⚠ Limitations

- Inference latency depends on hardware
- OCR text extraction may hallucinate
- No object tracking across frames
- No depth estimation
- CPU inference can be slow (>5–10 sec per scan)
- Model download required on first run (~5–6GB)

## 🔮 Future Improvements

- Continuous streaming inference
- Depth + distance estimation
- Lightweight Mobile VLM
- Edge deployment
- Hazard prioritization logic
- Quantized model (4-bit / 8-bit)
- Docker containerization

## 🏆 Use Cases

- Accessibility research
- Hackathon demos
- Assistive navigation systems
- Multimodal AI experimentation

## 📜 License

Add appropriate license (MIT recommended for hackathon).