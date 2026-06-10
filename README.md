# Glaucoma Classification - Mini Project

Summer Internship Program project for classifying glaucoma from retinal fundus images.

## Dataset

- **Source:** [Google Drive Dataset](https://drive.google.com/file/d/1bnzDDyynsmxK-4zcef5wzudq8B00RX4O/view?usp=sharing)
- **Classes:**
  - `RG` — Referable Glaucoma (positive class)
  - `NRG` — Non-Referable Glaucoma / Normal (negative class)
- **Total:** 5,000 images (2,500 per class)

## Project Structure

```
glaucoma_classification/
├── data/
│   └── train/
│       ├── RG/          # Glaucoma images
│       └── NRG/         # Normal images
├── src/
│   ├── data_preparation.py   # Train/Val/Test split
│   ├── neural_network.py     # Task 1: CNN model
│   ├── ml_classifiers.py     # Task 2: SVM & Random Forest
│   └── utils.py              # Metrics & helpers
├── results/                  # Saved metrics & trained model
├── main.py                   # Run all tasks
└── requirements.txt
```

## Tasks

### Task 1: Neural Network Classification
- Split data into **Training (70%)**, **Validation (15%)**, and **Testing (15%)**
- Train a Convolutional Neural Network (CNN)
- Report **Accuracy** and **Error Rate**

### Task 2: Machine Learning Classification
- Train **Support Vector Machine (SVM)**
- Train **Random Forest**
- Evaluate both classifiers on the test set

## Setup

```bash
cd glaucoma_classification
pip install -r requirements.txt
```

**Note:** This project uses **PyTorch** (not TensorFlow) for the neural network, which works reliably with conda on Apple Silicon Macs.

## Run

```bash
# Run all tasks
python main.py

# Run only neural network (Task 1)
python main.py --task nn

# Run only ML classifiers (Task 2)
python main.py --task ml

# Custom training epochs
python main.py --epochs 20 --batch-size 32
```

## Output

Results are saved in the `results/` folder:
- `neural_network_results.json`
- `svm_results.json`
- `random_forest_results.json`
- `glaucoma_cnn_model.pt` (trained CNN model weights)
