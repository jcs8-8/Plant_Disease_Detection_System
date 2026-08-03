# 🌿 Plant Disease Detection System

A deep learning system for automated plant leaf disease diagnosis, model evaluation, and treatment recommendations.

---

## 📁 Repository Structure

```
Plant_Disease_Detection_System/
├── data/                  # Dataset storage (Git-ignored content)
│   ├── raw/               # Original uncompressed images
│   ├── processed/         # Resized, augmented, & split datasets
│   └── sample/            # Small test/demo sample images
├── notebooks/             # Exploratory Data Analysis & experiments
├── src/                   # Core modular Python packages
│   ├── preprocessing/     # Data loading, augmentation & normalization
│   ├── model/             # CNN architectures & transfer learning models
│   ├── train/             # Training loops, callbacks, & hyperparameter logging
│   ├── evaluate/          # Metrics, confusion matrices, ROC & Grad-CAM
│   └── predict/           # Inference pipeline & leaf disease prediction
├── app/                   # Web Application
│   └── dashboard/         # Streamlit interactive UI dashboard
├── models/                # Saved model weights & checkpoints (.h5, .keras)
├── reports/               # Training logs, performance metrics & visual outputs
├── tests/                 # Unit tests & environment verification
├── requirements.txt       # Project dependencies
├── setup.py               # Setup & environment check script
├── setup.sh               # Linux/macOS setup launcher
└── setup.bat              # Windows setup launcher
```

---

## ⚙️ Environment Setup & Installation

### Option 1: Automated Setup Script
Run the platform-specific setup launcher to automatically create a virtual environment, install requirements, and verify TensorFlow/GPU availability:

- **Windows (Command Prompt / PowerShell):**
  ```cmd
  setup.bat
  ```

- **Linux / macOS:**
  ```bash
  chmod +x setup.sh
  ./setup.sh
  ```

### Option 2: Manual Installation
1. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Run environment & TensorFlow/GPU verification:
   ```bash
   python setup.py --skip-install
   ```

---

## 🧪 Running Tests
Run environment smoke tests using `pytest`:
```bash
pytest tests/
```
