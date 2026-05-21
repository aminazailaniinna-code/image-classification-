# 🧠 Face Image Classification
### IMT 503 – Artificial Intelligence Assignment
By AMINA ZAILANI INNA
ID. NO. IMT/21U/1631
A beginner-friendly face image classifier built with TensorFlow and CNN.

---

## 📁 Project Structure

```
image-classification/
│
├── dataset/                  ← Put your face image folders here
│   ├── happy/
│   ├── sad/
│   ├── angry/
│   ├── neutral/
│   └── surprised/
│
├── model/                    ← Trained model is saved here
│
├── main.py                   ← Train the model
├── predict.py                ← Predict a new image
├── generate_sample_dataset.py← Generate test data (if no dataset)
├── requirements.txt          ← Required libraries
└── README.md                 ← This file
```

---

## ⚙️ Setup Instructions

### 1. Create & Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Option A – I have a real dataset
Place your images inside the `dataset/` folder like this:
```
dataset/
  happy/    ← all happy face images
  sad/      ← all sad face images
  angry/    ← all angry face images
```
Then run:
```bash
python main.py
```

### Option B – I don't have a dataset yet (for testing)
```bash
python generate_sample_dataset.py   # Creates dummy images
python main.py                      # Trains on dummy images
```

### Predict a New Image
```bash
python predict.py path/to/face.jpg
```

---

## 📊 Output Files
| File | Description |
|---|---|
| `model/face_classifier.h5` | Saved trained model |
| `training_results.png` | Accuracy & Loss graphs |
| `confusion_matrix.png` | Confusion matrix |
| `prediction_result.png` | Result of prediction |

---

## 🎓 Classes Supported
- 😠 Angry
- 😊 Happy
- 😐 Neutral
- 😢 Sad
- 😲 Surprised

> You can add more classes by creating more subfolders in `dataset/`
> and updating `CLASS_NAMES` in `predict.py`.
