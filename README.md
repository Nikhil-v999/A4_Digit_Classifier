# A4 — Digit Classifier (Neural Network)

Handwritten digit classification using a fully connected neural network on MNIST.
Part of Phase A ML projects — revisiting Andrew Ng's ML Specialization (Course 2).

## Dataset
MNIST — 70,000 grayscale 28×28 images, 10 digit classes (0–9)
- 60,000 training samples, 10,000 test samples
- Built-in via `keras.datasets.mnist` — no download needed
- Balanced classes (~5,400–6,700 samples per digit)

## Architecture
```
Flatten (28×28 → 784)
→ Dense(128, ReLU)
→ Dropout(0.2)
→ Dense(10, Softmax)

Total parameters: 101,770
```

## Results
| Metric | Value |
|---|---|
| Test Accuracy | 97.95% |
| Test Loss | 0.0639 |
| Best Val Loss | 0.0651 (epoch 5) |
| Stopped at | Epoch 7 (EarlyStopping) |

Per-class recall — strongest to weakest:
- Digit 0: 99.29% — easiest, unique closed oval
- Digit 8: 96.71% — hardest, two loops confused with 0, 2, 3

## Techniques Used
- Normalization (0–255 → 0–1)
- ReLU activation (non-linearity in hidden layer)
- Softmax output (multiclass probability distribution)
- Dropout regularization (prevent overfitting)
- Adam optimizer (adaptive learning rates)
- EarlyStopping (restore best weights)
- K-Fold cross-validation (documented, not used — overkill for 60k samples)


## How to Run
```bash
# 1. Clone the repo
git clone https://github.com/Nikhil-v999/ML_Projects.git
cd ML_Projects/Basic/A4_Digit_Classifier

# 2. Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate

# 3. Install dependencies
pip install tensorflow numpy matplotlib seaborn scikit-learn

# 4. Run the notebook
jupyter notebook digit_classifier.ipynb
```

## Project Structure
```
A4_Digit_Classifier/
├── digit_classifier.ipynb   # main notebook
└── README.md
```
