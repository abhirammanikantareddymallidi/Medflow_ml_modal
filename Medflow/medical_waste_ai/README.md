# AI-Based Medical Waste Classification and Colour-Coded Bin Recommendation

An end-to-end Computer Vision & Deep Learning system utilizing **MobileNetV3-Large Transfer Learning** and **Streamlit** to classify biomedical waste items and recommend disposal bins per **Biomedical Waste Management Rules, 2016 (India)**.

---

## 1. Problem Statement

Improper segregation of biomedical waste poses critical environmental and health hazards, including infectious disease transmission, toxic emissions from improper incineration, and occupational hazards for sanitation workers. Automating waste identification at source with visual AI significantly reduces human error.

---

## 2. Architecture & Pipeline

```text
                 USER
                   │
                   ▼
             Upload Image
                   │
                   ▼
          Image Preprocessing (224x224 RGB, MobileNetV3 Normalization)
                   │
                   ▼
       MobileNetV3-Large Backbone + GAP + Dropout + Dense Softmax Head
                   │
                   ▼
          Waste Item Prediction (Confidence Score & Top-K)
                   │
                   ▼
          Waste Category & Bin Colour Mapping
                   │
                   ▼
       ┌─────────────────────────────────────────────────┐
       │ Detected: Used Gloves                           │
       │ Category: Contaminated Recyclable Plastic Waste │
       │ Bin: RED (🔴)                                   │
       │ Confidence: 96.42%                              │
       └─────────────────────────────────────────────────┘
```

> **Design Principle**: The neural network classifies specific waste items, while a rule-based deterministic lookup (`waste_mapping.py`) determines the bin colour and category.

---

## 3. Bin Colour Guide (BMW Rules 2016)

* 🟡 **YELLOW BIN**: Anatomical, soiled cotton/linen, bandages, expired pharmaceuticals, chemical waste.
* 🔴 **RED BIN**: Contaminated recyclable plastics (used gloves, IV tubes, catheters, syringes without needle, tubing).
* ⬜ **WHITE BIN**: Sharps waste (needles, scalpels, blades, syringes with needles, contaminated sharps).
* 🔵 **BLUE BIN**: Glassware and metallic implants (medicine vials, ampoules, broken glass, bottles, metal implants).

---

## 4. Setup & Installation

```bash
# Clone or navigate to the directory
cd medical_waste_ai

# Install dependencies
pip install -r requirements.txt
```

---

## 5. Usage Commands

### 1. Train the Model
```bash
python train.py
```
* Generates `models/medical_waste_mobilenetv3.keras`
* Generates `classes.txt`
* Saves training curves to `results/accuracy.png` and `results/loss.png`

### 2. Evaluate on Test Dataset
```bash
python evaluate.py
```
* Calculates Accuracy, Precision, Recall, F1-Score
* Saves confusion matrix to `results/confusion_matrix.png`

### 3. CLI Prediction
```bash
python predict.py path/to/image.jpg
```

### 4. Launch Streamlit Web UI
```bash
streamlit run app.py
```

---

## 6. Limitations & Considerations

* Classification may fail on low-quality, blurry, or severely obscured items.
* Multiple mixed items in a single frame should be separated before classification.
* Always adhere to local institutional safety guidelines and protocols.

---

## 7. Future Roadmap

* Real-time edge camera deployment (Raspberry Pi / Jetson).
* YOLO-based multi-object biomedical waste detection and segmentation.
* Integration with automated smart bin lids & hospital waste tracking dashboards.
