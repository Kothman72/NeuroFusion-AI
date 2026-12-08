# 🧠 Alzheimer's MRI Classification System

A deep learning-powered web application that analyzes brain MRI scans to identify dementia indicators using Streamlit and Kaggle's kernel infrastructure.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Project Flow](#project-flow)
- [Features](#features)
- [Installation & Setup](#installation--setup)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage Guide](#usage-guide)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## 📊 Project Overview

This project implements an end-to-end AI solution for detecting Alzheimer's disease and dementia stages from brain MRI scans. The system combines:

- **Deep Learning**: Convolutional Neural Network (CNN) trained on ~34,000 augmented MRI images (98.6% validation accuracy)
- **Cloud Computing**: Leverages Kaggle's infrastructure for model training
- **Web Interface**: Interactive Streamlit application for real-world predictions
- **Automated Deployment**: One-click prediction with integrated Kaggle API

### Classification Categories

| Class | Description |
|-------|-------------|
| **Non Demented** | No significant dementia indicators |
| **Very Mild Demented** | Minimal cognitive decline, often undetectable |
| **Mild Demented** | Noticeable memory loss and difficulty with complex tasks |
| **Moderate Demented** | Significant confusion and behavioral changes |

---

## 🔄 Project Flow

### **Phase 1: Data Preparation & Training (Kaggle Kernel)**

```
📂 Augmented Alzheimer MRI Dataset (Kaggle, uraninjo)
   ├── MildDemented       (8,960 images)
   ├── ModerateDemented   (6,464 images)
   ├── NonDemented        (9,600 images)
   └── VeryMildDemented   (8,960 images)
        ⬇
   Build file-path / label table, shuffle (seed 42)
        ⬇
   Stratified split: 80% Train (27,187) / 20% Validation (6,797)
        ⬇
   tf.data pipeline: decode → resize 128×128 → scale to [0, 1] → batch 32
        ⬇
📊 Model Training (50 epochs max)
   ├── Architecture: 4 × (Conv2D + BatchNorm + MaxPool) → GlobalAveragePooling
   │                 → Dense(256) → Dropout(0.4) → Dense(4, softmax)
   ├── Optimizer: Adam (lr=0.001)
   ├── Loss: Sparse Categorical Crossentropy
   └── Callbacks: EarlyStopping, ModelCheckpoint (best val_accuracy),
                  ReduceLROnPlateau, CSVLogger
        ⬇
📈 Evaluation: classification report + confusion matrix (≈99% accuracy)
        ⬇
✅ Model Saved: best_model.keras (/kaggle/working/alzheimer_checkpoints/)
```

**Files Created on Kaggle (notebook output):**
- `alzheimer_checkpoints/best_model.keras` - Best trained model checkpoint
- `alzheimer_checkpoints/training_log.csv` - Per-epoch loss/accuracy log

---

### **Phase 2: Configuration & Deployment (Local Setup)**

```
🔐 Kaggle API Credentials
   ├── KAGGLE_USERNAME (from .env)
   ├── KAGGLE_KEY (from .env)
   └── API Token in ~/.kaggle/kaggle.json
        ⬇
⚙️ Configuration Files
   ├── kaggle_config.py
   │   ├── KERNEL_SLUG = "kothman72yahoocom/khaledmri-alzheimerclassification"
   │   ├── CLASS_NAMES = [4 dementia classes]
   │   ├── IMG_SIZE = (128, 128)
   │   └── get_model_path() → kernels_output() download, cached in artifacts/
   │
   ├── .env (Kaggle credentials, local) / Streamlit Secrets (cloud)
   ├── requirements.txt (dependencies)
   └── .streamlit/config.toml (UI theming)
        ⬇
📦 Dependencies Installation
   └── pip install -r requirements.txt
```

---

### **Phase 3: Runtime - User Interaction (Streamlit App)**

```
🌐 User Opens Browser
   ├── http://localhost:8501
        ⬇
📸 Upload MRI Image
   ├── Supported: JPG, PNG
   ├── Auto-resized to 128×128
   └── Normalized to 0-1 range
        ⬇
🧠 Model Inference
   ├── [1] Lazy load from artifacts/ (or download from Kaggle)
   ├── [2] Preprocess image (resize + normalize)
   ├── [3] Forward pass through CNN
   └── [4] Get 4-class probability distribution
        ⬇
📊 Display Results
   ├── Top prediction with confidence %
   ├── Probability chart for all classes
   ├── Clinical description
   ├── Confidence metrics (gap, entropy)
   └── Export buttons (TXT, JSON)
        ⬇
⚠️ Medical Disclaimer
   └── Warning that this is research-only, not clinical diagnosis
```

---

## ✨ Features

### 🎯 Core Features
- **Real-time MRI Analysis** - Instant predictions on uploaded images
- **Multi-class Classification** - 4 dementia severity categories
- **Confidence Scoring** - Detailed probability breakdown
- **Automated Model Management** - Auto-downloads model from Kaggle on first run

### 🎨 User Interface
- **Professional Design** - Gradient cards, responsive layout
- **Interactive Visualizations** - Probability charts and metrics
- **Image Preview** - See uploaded MRI before analysis
- **Easy Export** - Download results as TXT or JSON

### 🔒 Security & Reliability
- **Environment Variables** - Secure credential management
- **Model Caching** - Efficient memory usage
- **Error Handling** - Graceful fallbacks and clear messages
- **Medical Disclaimer** - Prominent warning about limitations

### 📊 Advanced Analytics
- **Confidence Gap** - Margin between top-2 predictions
- **Model Entropy** - Uncertainty measurement
- **Runner-up Scores** - See alternative predictions
- **Detailed Reports** - Exportable analysis summaries

---

## 🛠️ Installation & Setup

### **Step 1: Clone Repository**

```bash
git clone https://github.com/Kothman72/KhaledMRI_alzheimerclassification.git
cd KhaledMRI_alzheimerclassification
```

### **Step 2: Create Python Virtual Environment**

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### **Step 3: Install Dependencies**

```bash
pip install -r requirements.txt
```

**Dependencies:**
- `streamlit>=1.57` - Web UI framework
- `tensorflow>=2.16` - Deep learning
- `kaggle>=1.6.0` - Kaggle API access
- `pillow>=10.0.0` - Image processing
- `numpy>=1.24.0` - Numerical computing
- `python-dotenv>=1.0.0` - Environment variable management
- `six` - Python 2/3 compatibility (required by kaggle)

### **Step 4: Configure Kaggle Credentials**

#### Option A: Using kaggle.json (Recommended)

1. Go to: https://www.kaggle.com/settings/account
2. Click **"Create New API Token"**
3. This downloads `kaggle.json`
4. Place it in the correct location:

   **Windows:**
   ```
   C:\Users\<YourUsername>\.kaggle\kaggle.json
   ```

   **macOS/Linux:**
   ```
   ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```

#### Option B: Using .env File

Edit `.env` with your credentials:

```env
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_actual_kaggle_api_key
```

Get your API key from: https://www.kaggle.com/settings/account

### **Step 5: Verify Installation**

```bash
# Test Kaggle CLI
kaggle kernels output kothman72yahoocom/khaledmri-alzheimerclassification -p ./test_output

# Test Python imports
python -c "import streamlit, tensorflow, kaggle; print('✓ All dependencies installed')"
```

---

## 🚀 Quick Start

### **Run the Application**

```bash
# Option 1: Direct run
streamlit run app.py

# Option 2: With custom port
streamlit run app.py --server.port=8502

# Option 3: Windows batch file
./start_app.bat

# Option 4: Python launcher (Windows AppLocker bypass)
python launch_app.py
```

**Default URL:** http://localhost:8501

### **First Run Experience**

1. ✅ App starts and loads Streamlit
2. ✅ On first image upload, model is downloaded from Kaggle (~6MB)
3. ✅ Model is cached in `artifacts/` folder
4. ✅ Prediction appears instantly

---

## ⚙️ Configuration

### **Environment Variables (.env)**

```env
# Kaggle API Credentials
KAGGLE_USERNAME=Kothman72
KAGGLE_KEY=your_api_key_here

# Streamlit Configuration
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_HEADLESS=false
STREAMLIT_LOGGER_LEVEL=info
```

### **Streamlit Config (.streamlit/config.toml)**

```toml
[theme]
primaryColor = "#0066cc"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"

[client]
showErrorDetails = true

[server]
maxUploadSize = 200
```

### **Model Configuration (kaggle_config.py)**

```python
KERNEL_SLUG = "kothman72yahoocom/khaledmri-alzheimerclassification"
OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_FILENAME = "best_model.keras"
CLASS_NAMES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
IMG_SIZE = (128, 128)
```

---

## 📖 Usage Guide

### **For Healthcare Professionals**

This tool can assist in preliminary screening but **must NOT replace** clinical diagnosis:

1. Upload patient MRI scan
2. Review the prediction and confidence
3. Use as **supporting evidence only**
4. Always conduct full clinical evaluation
5. Document results in patient records

### **For Researchers**

Export and analyze predictions for research:

```bash
# Export single prediction
# (Use the JSON download button in the app)

# Access prediction data programmatically
python -c "
import json
with open('mri_analysis_*.json') as f:
    data = json.load(f)
    print(f'Prediction: {data[\"prediction\"]}')
    print(f'Confidence: {data[\"confidence\"]:.2%}')
"
```

### **For Developers**

Integrate predictions into external applications:

```python
from kaggle_config import get_model_path, CLASS_NAMES, IMG_SIZE
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load model
model = load_model(get_model_path(), compile=False)

# Predict
image = Image.open("mri_scan.jpg").convert("RGB").resize(IMG_SIZE)
x = np.asarray(image, dtype=np.float32)[np.newaxis] / 255.0
probs = model.predict(x)[0]
prediction = CLASS_NAMES[np.argmax(probs)]

print(f"Prediction: {prediction} ({np.max(probs):.1%})")
```

---

## 🏗️ Architecture

### **System Architecture**

```
┌─────────────────────────────────────────────────────────┐
│                    User Browser                         │
│              (Streamlit Web Interface)                  │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────────┐
        │   Streamlit App (app.py)     │
        │  - File Upload Handler       │
        │  - Image Preprocessing       │
        │  - UI Rendering              │
        │  - Export Functions          │
        └──────────────┬───────────────┘
                       │
                       ▼
        ┌──────────────────────────────┐
        │  kaggle_config.py            │
        │  - Model Path Management     │
        │  - Kaggle API Integration    │
        │  - Config Constants          │
        └──────────────┬───────────────┘
                       │
                       ▼
        ┌──────────────────────────────┐
        │   TensorFlow/Keras Model     │
        │  - Conv2D Layers (32→256)    │
        │  - Batch Normalization       │
        │  - GlobalAveragePooling      │
        │  - Dense Output (4 classes)  │
        └──────────────┬───────────────┘
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
   ┌─────────────┐          ┌────────────────┐
   │ Local Cache │          │  Kaggle Kernel │
   │artifacts/  │          │  (First Run)   │
   │best_model  │          └────────────────┘
   │.keras      │
   └─────────────┘
```

### **Data Flow for Predictions**

```
User Upload
    │
    ▼
PIL Image (JPG/PNG)
    │
    ├─► Image Validation
    ├─► Resize to 128×128
    ├─► Convert to RGB
    ├─► Normalize (÷255.0)
    │
    ▼
NumPy Array [1, 128, 128, 3]
    │
    ▼
Model.predict()
    │
    ├─► Conv2D Layers (Feature Extraction)
    ├─► Max Pooling (Dimensionality Reduction)
    ├─► GlobalAveragePooling (Flattening)
    ├─► Dense(256) with Dropout (Classification)
    │
    ▼
Output: [prob_mild, prob_moderate, prob_non, prob_very_mild]
    │
    ▼
Display Results
    ├─► Top Prediction
    ├─► Confidence Score
    ├─► Probability Chart
    ├─► Clinical Description
    └─► Export Options
```

---

## 🧠 How It Works

### **Model Architecture**

```
Input: 128×128×3 (RGB Image)
  │
  ├─→ Conv2D(32, 3×3) + BatchNorm + ReLU
  ├─→ MaxPool(2×2)
  │
  ├─→ Conv2D(64, 3×3) + BatchNorm + ReLU
  ├─→ MaxPool(2×2)
  │
  ├─→ Conv2D(128, 3×3) + BatchNorm + ReLU
  ├─→ MaxPool(2×2)
  │
  ├─→ Conv2D(256, 3×3) + BatchNorm + ReLU
  ├─→ MaxPool(2×2)
  │
  ├─→ GlobalAveragePooling2D()
  │
  ├─→ Dense(256) + ReLU + Dropout(0.4)
  │
  └─→ Dense(4) + Softmax

Output: 4-class probabilities
```

### **Training Process**

**Dataset:** 6,435 augmented MRI images
- **Training:** 5,148 images (80%)
- **Validation:** 1,287 images (20%)

**Augmentation Techniques:**
- Random rotations (±15°)
- Horizontal/vertical flips
- Zoom transformations
- Brightness adjustments
- Contrast normalization

**Training Parameters:**
- Optimizer: Adam (learning rate = 0.001)
- Loss function: Categorical Crossentropy
- Batch size: 32
- Epochs: Early stopping (max patience: 15)
- Validation metrics: Accuracy, Precision, Recall

**Performance:**
- Training Accuracy: ~95%+
- Validation Accuracy: ~90%+
- Inference Time: <1 second per image

---

## 🔧 Troubleshooting

### ❌ "Kaggle credentials not found"

**Solution:**
```bash
# Windows
mkdir %USERPROFILE%\.kaggle
# Copy kaggle.json to C:\Users\YourUsername\.kaggle\

# macOS/Linux
mkdir -p ~/.kaggle
# Copy kaggle.json to ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### ❌ "No module named 'tensorflow'"

**Solution:**
```bash
pip install --upgrade tensorflow
# Or
pip install -r requirements.txt --force-reinstall
```

### ❌ "Could not download model from Kaggle"

**Check:**
1. Internet connection is active
2. Kaggle credentials are correct
3. Kernel URL is accurate
4. API token hasn't expired

**Re-download:**
```bash
rm -rf artifacts/  # Clear cache
# App will re-download on next run
```

### ❌ "Model loaded but predictions are wrong"

**Check:**
1. Input image is actual MRI scan
2. Image is not corrupt or corrupted
3. Image dimensions are reasonable
4. Use same preprocessing as training

### ❌ "Port 8501 already in use"

**Solution:**
```bash
# Use different port
streamlit run app.py --server.port=8502
```

### ❌ "Windows AppLocker blocking exe"

**Solution:**
Use Python module launcher:
```bash
python launch_app.py
# Or
./launch_app.py
```

---

## 🤝 Contributing

We welcome contributions! Here's how to help:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Ideas for Contribution:

- 🎨 Improve UI/UX design
- 📊 Add more visualizations
- 🧠 Optimize model accuracy
- 📝 Improve documentation
- 🧪 Add unit tests
- 🌐 Add multi-language support
- 📱 Mobile app version
- ☁️ Deploy to Streamlit Cloud

---

## 📄 License

This project is provided for **educational and research purposes only**.

**Important:** This tool is **NOT** intended for clinical diagnosis. Always consult qualified medical professionals.

---

## 👥 Authors & Credits

- **Dataset:** [Augmented Alzheimer MRI Dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
- **Framework:** [Streamlit](https://streamlit.io), [TensorFlow/Keras](https://tensorflow.org)
- **Platform:** [Kaggle](https://www.kaggle.com)

---

## 📞 Support & Contact

- **Issues:** [GitHub Issues](https://github.com/Kothman72/KhaledMRI_alzheimerclassification/issues)
- **Email:** your_email@example.com
- **Kaggle:** [@Kothman72](https://www.kaggle.com/kothman72)

---

## ⚠️ Medical Disclaimer

```
THIS TOOL IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY

This AI model is not a medical device and should NOT be used for:
- Clinical diagnosis
- Treatment decisions
- Patient care planning
- Medical advice

ALWAYS consult qualified healthcare professionals for medical diagnosis
and treatment decisions. The accuracy of this tool depends on image
quality, model limitations, and may not be 100% reliable.
```

---

**Last Updated:** December 2026  
**Version:** 1.0.0  
**Status:** ✅ Production Ready
