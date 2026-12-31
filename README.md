# 🎭 Real-Time Emotion Detection

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/DeepFace-FF6F00?style=for-the-badge" />
  <img src="https://img.shields.io/badge/AI-Computer%20Vision-green?style=for-the-badge" />
</p>
## 🌐 Live Demo

[🚀 Launch Real-Time Emotion Detection](https://real-time-emotion-detection-ddow7rxbvbkrd2qpcbpexd.streamlit.app/)
### 🧠 An Intelligent Approach to Understanding Facial Expressions

An AI-powered real-time facial emotion recognition system built using Python, OpenCV and DeepFace. The application analyzes live webcam feeds and classifies facial expressions using deep learning and computer vision techniques.

---

## 📌 Project Overview

Human emotions play an important role in communication, learning and social interaction. Artificial intelligence and computer vision make it possible to analyze visible facial expressions automatically.

This project explores facial emotion recognition through a live webcam interface. It combines image processing and deep learning to identify emotion categories from facial images in real time.

The project demonstrates the practical integration of:

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Facial Image Processing
- Real-Time Video Analysis
- Python Application Development

---

## ✨ Key Features

- 🎥 **Live Webcam Processing** – Captures video frames in real time.
- 🤖 **AI-Based Emotion Analysis** – Uses DeepFace for facial emotion analysis.
- 👁️ **Facial Detection** – Identifies faces in webcam frames.
- 📊 **Emotion Classification** – Classifies facial expressions into emotion categories.
- ⚡ **Real-Time Processing** – Analyzes frames while the application is running.
- 🐍 **Python-Based Implementation** – Combines machine learning and computer vision libraries.
- 🖥️ **Interactive Interface** – Displays webcam video through an OpenCV window.
- 🔍 **Webcam Testing** – Includes a separate webcam testing script.

---

## 🎭 Emotion Categories

DeepFace supports the following facial expression categories:

| Emotion | Description |
|---|---|
| 😊 Happy | Positive facial expression |
| 😢 Sad | Sad facial expression |
| 😠 Angry | Angry facial expression |
| 😲 Surprise | Surprised facial expression |
| 😨 Fear | Fearful facial expression |
| 🤢 Disgust | Disgusted facial expression |
| 😐 Neutral | Neutral facial expression |

Actual displayed results depend on the implemented script and model output.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and webcam capture |
| DeepFace | Facial analysis and emotion recognition |
| Deep Learning | Facial expression classification |
| TensorFlow / Keras | Deep learning model support |
| NumPy | Numerical and image data processing |
| Git | Version control |
| GitHub | Project hosting |

---

## 🏗️ System Architecture

```text
       ┌─────────────────────┐
       │     User Webcam     │
       └──────────┬──────────┘
                  │
                  ▼
       ┌─────────────────────┐
       │   OpenCV Capture    │
       └──────────┬──────────┘
                  │
                  ▼
       ┌─────────────────────┐
       │   Facial Analysis   │
       └──────────┬──────────┘
                  │
                  ▼
       ┌─────────────────────┐
       │   DeepFace Model    │
       └──────────┬──────────┘
                  │
                  ▼
       ┌─────────────────────┐
       │ Emotion Prediction  │
       └──────────┬──────────┘
                  │
                  ▼
       ┌─────────────────────┐
       │   Result Display    │
       └─────────────────────┘
```

---

## ⚙️ How It Works

1. The webcam captures a live video stream.
2. OpenCV reads individual video frames.
3. The application sends facial image data for analysis.
4. DeepFace processes the facial expressions.
5. The model predicts the dominant emotion category.
6. The application displays the analysis result.

---

## 📂 Project Structure

```text
Real-Time-Emotion-Detection/
│
├── emotion_detection.py    # Main emotion detection program
├── test_webcam.py          # Webcam testing program
├── .gitignore              # Ignored files and folders
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

The `requirements.txt` file can be generated during setup if not already included.

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or 3.11 (recommended starting versions)
- Webcam
- VS Code or another Python IDE
- Git
- Internet connection for initial model downloads

### 1️⃣ Clone the repository

```bash
git clone https://github.com/meghana-nav/Real-Time-Emotion-Detection.git
```

```bash
cd Real-Time-Emotion-Detection
```

### 2️⃣ Create a virtual environment

```bash
python -m venv venv
```

### 3️⃣ Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4️⃣ Install dependencies

If `requirements.txt` is available:

```bash
pip install -r requirements.txt
```

Alternatively:

```bash
pip install opencv-python deepface tf-keras
```

### 5️⃣ Test the webcam

```bash
python test_webcam.py
```

### 6️⃣ Run the emotion detection application

```bash
python emotion_detection.py
```

### 7️⃣ Exit the application

Press **Q** inside the webcam window to stop the application.

---

## 💻 Sample Application Output

```text
Real-Time Emotion Detection Started
Press Q to exit
```

Example emotion predictions:

```text
Detected Emotion: Happy
Detected Emotion: Neutral
Detected Emotion: Surprise
```

These are illustrative results. Actual predictions vary with facial expressions, lighting, camera quality and model behavior.

---

## 📸 Project Screenshots

Screenshots of the working application can be added here.

---

## 🎯 Applications

Potential use cases include:

- Smart learning environments
- Human-computer interaction
- AI-powered interactive applications
- Computer vision research
- Educational machine learning demonstrations
- Facial expression analysis experiments
- Intelligent multimedia systems

---

## 🚧 Future Enhancements

- 📈 Emotion confidence score visualization
- 📊 Emotion history and analytics dashboard
- 🌐 Web-based emotion detection interface
- 👥 Multiple-face emotion detection
- 🎨 Improved graphical user interface
- ⚡ Performance optimization
- 🧪 Model accuracy evaluation
- 📱 Cross-platform deployment
- 🔒 Privacy-focused local processing
- 🧠 Integration with an AI study focus tracker

---

## ⚠️ Limitations

- Facial expressions do not necessarily represent a person's actual emotional state.
- Predictions can vary with lighting, face angle and image quality.
- The model may produce incorrect classifications.
- The application should not be used for medical diagnosis, psychological assessment or high-stakes decision-making.
- Performance depends on the installed dependencies and available hardware.

---

## 📚 Learning Outcomes

Through this project, I explored:

- Python programming
- Real-time webcam integration
- OpenCV image processing
- DeepFace facial analysis
- Deep learning application integration
- Virtual environment management
- Debugging AI applications
- Git and GitHub version control

---

## 👩‍💻 Author

**Meghana**

Aspiring AI and Machine Learning Developer

GitHub: [meghana-nav](https://github.com/meghana-nav)

---



**Built with Python, Artificial Intelligence and Computer Vision.**
