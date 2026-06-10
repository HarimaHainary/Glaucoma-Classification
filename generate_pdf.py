#!/usr/bin/env python3
"""Generate PDF submission report for Glaucoma Classification Mini Project."""

import json
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
from fpdf import FPDF

PROJECT_DIR = Path(__file__).parent
RESULTS_DIR = PROJECT_DIR / "results"
OUTPUT_PDF = PROJECT_DIR / "Glaucoma_Classification_Project_Report.pdf"
CHART_PATH = PROJECT_DIR / "results" / "accuracy_comparison.png"


def load_results():
    results = {}
    for name, key in [
        ("Neural Network", "neural_network_results.json"),
        ("SVM", "svm_results.json"),
        ("Random Forest", "random_forest_results.json"),
    ]:
        path = RESULTS_DIR / key
        if path.exists():
            with open(path, encoding="utf-8") as f:
                results[name] = json.load(f)
    return results


def create_chart(results: dict) -> Path:
    names = list(results.keys())
    accuracies = [results[n]["accuracy"] * 100 for n in names]
    error_rates = [results[n]["error_rate"] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(names))
    width = 0.35
    ax.bar([i - width / 2 for i in x], accuracies, width, label="Accuracy (%)", color="#2E86AB")
    ax.bar([i + width / 2 for i in x], error_rates, width, label="Error Rate (%)", color="#E94F37")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Model Performance Comparison - Test Set")
    ax.legend()
    ax.set_ylim(0, 100)
    for i, acc in enumerate(accuracies):
        ax.text(i - width / 2, acc + 1, f"{acc:.1f}%", ha="center", fontsize=9)
    plt.tight_layout()
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()
    return CHART_PATH


class ReportPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(100, 100, 100)
            self.cell(0, 8, "Glaucoma Classification - Summer Internship Mini Project", align="C")
            self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 60, 90)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def sub_title(self, title: str):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(50, 50, 50)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def bullet(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 6, f"  -  {text}")
        self.ln(1)

    def code_block(self, text: str):
        self.set_font("Courier", "", 8)
        self.set_fill_color(245, 245, 245)
        self.set_text_color(20, 20, 20)
        for line in text.split("\n"):
            self.cell(0, 5, line, new_x="LMARGIN", new_y="NEXT", fill=True)
        self.ln(3)


def build_pdf():
    results = load_results()
    if not results:
        raise FileNotFoundError("No results found. Run 'python main.py' first.")

    chart_path = create_chart(results)
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=20)

    # Title page
    pdf.add_page()
    pdf.ln(50)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(20, 50, 80)
    pdf.cell(0, 12, "Glaucoma Classification", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 12, "Mini Project Report", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(0, 10, "Summer Internship Program", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(20)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Submission Date: {date.today().strftime('%B %d, %Y')}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(30)
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(0, 6, "This report documents the implementation and evaluation of neural network and machine learning models for automated glaucoma detection from retinal fundus images.", align="C")

    # 1. Introduction
    pdf.add_page()
    pdf.section_title("1. Introduction")
    pdf.body_text(
        "Glaucoma is a leading cause of irreversible blindness worldwide. Early detection through "
        "retinal fundus image analysis can help prevent vision loss. This mini project implements "
        "and compares multiple classification approaches to distinguish between glaucomatous (RG) "
        "and non-glaucomatous (NRG) retinal images."
    )
    pdf.sub_title("Project Objectives")
    pdf.bullet("Task 1: Build a Neural Network model for glaucoma classification")
    pdf.bullet("Task 2: Implement Support Vector Machine (SVM) and Random Forest classifiers")
    pdf.bullet("Split dataset into Training, Validation, and Testing sets")
    pdf.bullet("Evaluate all models using Accuracy and Error Rate metrics")

    # 2. Dataset
    pdf.section_title("2. Dataset")
    pdf.body_text(
        "The dataset was obtained from the provided Google Drive link. It contains retinal fundus "
        "images organized into two classes:"
    )
    pdf.bullet("RG (Referable Glaucoma) - Positive class (Glaucoma detected)")
    pdf.bullet("NRG (Non-Referable Glaucoma) - Negative class (Normal / No glaucoma)")
    pdf.bullet("Total images: 5,000 (2,500 per class)")
    pdf.bullet("Image format: JPG retinal fundus photographs")
    pdf.ln(2)
    pdf.sub_title("Data Split")
    pdf.body_text(
        "The dataset was split using stratified sampling (random seed = 42) to maintain class balance:"
    )
    pdf.code_block(
        "Training Set   : 3,500 images (70%) - 1,750 NRG, 1,750 RG\n"
        "Validation Set :   750 images (15%) -   375 NRG,   375 RG\n"
        "Testing Set    :   750 images (15%) -   375 NRG,   375 RG"
    )
    pdf.body_text(
        "Images were resized to 128x128 pixels and normalized to the range [0, 1] before training."
    )

    # 3. Task 1
    pdf.add_page()
    pdf.section_title("3. Task 1: Neural Network Classification")
    pdf.sub_title("Model Architecture")
    pdf.body_text(
        "A Convolutional Neural Network (CNN) was implemented using PyTorch with the following architecture:"
    )
    pdf.bullet("Conv2D (32 filters, 3x3) + ReLU + MaxPooling")
    pdf.bullet("Conv2D (64 filters, 3x3) + ReLU + MaxPooling")
    pdf.bullet("Conv2D (128 filters, 3x3) + ReLU + MaxPooling")
    pdf.bullet("Flatten + Dense (128) + ReLU + Dropout (0.5)")
    pdf.bullet("Output: Dense (1) with Sigmoid activation (binary classification)")
    pdf.ln(2)
    pdf.sub_title("Training Configuration")
    pdf.bullet("Optimizer: Adam (learning rate = 0.001)")
    pdf.bullet("Loss function: Binary Cross-Entropy with Logits")
    pdf.bullet("Batch size: 32")
    pdf.bullet("Epochs: 15 (with early stopping, patience = 3)")
    pdf.bullet("Framework: PyTorch")

    nn = results.get("Neural Network", {})
    pdf.sub_title("Results - Neural Network (Test Set)")
    pdf.code_block(
        f"Accuracy   : {nn.get('accuracy', 0) * 100:.2f}%\n"
        f"Error Rate : {nn.get('error_rate', 0) * 100:.2f}%\n"
        f"Correct    : {nn.get('correct', 0)} / {nn.get('total', 0)} images\n"
        f"Epochs Trained: {nn.get('epochs_trained', 'N/A')}"
    )

    # 4. Task 2
    pdf.section_title("4. Task 2: Machine Learning Classification")
    pdf.sub_title("4.1 Support Vector Machine (SVM)")
    pdf.body_text(
        "SVM was trained on flattened pixel features (128x128x3 = 49,152 features per image). "
        "Features were standardized using StandardScaler before training."
    )
    pdf.bullet("Kernel: RBF (Radial Basis Function)")
    pdf.bullet("C parameter: 1.0")
    pdf.bullet("Gamma: scale")
    svm = results.get("SVM", {})
    pdf.code_block(
        f"Accuracy   : {svm.get('accuracy', 0) * 100:.2f}%\n"
        f"Error Rate : {svm.get('error_rate', 0) * 100:.2f}%\n"
        f"Correct    : {svm.get('correct', 0)} / {svm.get('total', 0)} images"
    )

    pdf.sub_title("4.2 Random Forest")
    pdf.body_text(
        "Random Forest was trained on the same flattened pixel features without additional scaling."
    )
    pdf.bullet("Number of trees (n_estimators): 100")
    pdf.bullet("Max depth: 20")
    pdf.bullet("Random state: 42")
    rf = results.get("Random Forest", {})
    pdf.code_block(
        f"Accuracy   : {rf.get('accuracy', 0) * 100:.2f}%\n"
        f"Error Rate : {rf.get('error_rate', 0) * 100:.2f}%\n"
        f"Correct    : {rf.get('correct', 0)} / {rf.get('total', 0)} images"
    )

    # 5. Comparison
    pdf.add_page()
    pdf.section_title("5. Results Comparison")
    pdf.body_text("The following table summarizes the performance of all three models on the test set:")
    pdf.ln(2)

    # Table
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(46, 134, 171)
    pdf.set_text_color(255, 255, 255)
    col_w = [55, 35, 35, 35, 30]
    headers = ["Model", "Accuracy", "Error Rate", "Correct", "Total"]
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 8, h, border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)
    fill = False
    for name, data in results.items():
        pdf.set_fill_color(240, 248, 255) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.cell(col_w[0], 8, name, border=1, fill=True)
        pdf.cell(col_w[1], 8, f"{data['accuracy']*100:.2f}%", border=1, fill=True, align="C")
        pdf.cell(col_w[2], 8, f"{data['error_rate']*100:.2f}%", border=1, fill=True, align="C")
        pdf.cell(col_w[3], 8, str(data["correct"]), border=1, fill=True, align="C")
        pdf.cell(col_w[4], 8, str(data["total"]), border=1, fill=True, align="C")
        pdf.ln()
        fill = not fill

    pdf.ln(5)
    pdf.image(str(chart_path), w=170)
    pdf.ln(5)

    best = max(results.items(), key=lambda x: x[1]["accuracy"])
    pdf.body_text(
        f"Among the three models, {best[0]} achieved the highest test accuracy of "
        f"{best[1]['accuracy']*100:.2f}%. All models were evaluated on the same held-out test set "
        f"of 750 images to ensure fair comparison."
    )

    # 6. Conclusion
    pdf.section_title("6. Conclusion")
    pdf.body_text(
        "This project successfully implemented and evaluated three classification approaches for "
        "glaucoma detection from retinal fundus images. The dataset was properly split into "
        "training, validation, and testing sets. All models were evaluated using Accuracy and "
        "Error Rate as required."
    )
    pdf.bullet("Task 1 (Neural Network): CNN model trained with PyTorch on image data")
    pdf.bullet("Task 2 (Machine Learning): SVM and Random Forest trained on pixel features")
    pdf.bullet("All evaluation metrics reported on the independent test set")

    # 7. Project structure
    pdf.add_page()
    pdf.section_title("7. Project Structure")
    pdf.code_block(
        "glaucoma_classification/\n"
        "|-- main.py                  # Run all tasks\n"
        "|-- requirements.txt         # Dependencies\n"
        "|-- download_data.py         # Dataset download script\n"
        "|-- data/train/RG/           # Glaucoma images\n"
        "|-- data/train/NRG/          # Normal images\n"
        "|-- src/\n"
        "|   |-- data_preparation.py  # Data loading & splitting\n"
        "|   |-- neural_network.py    # Task 1: CNN model\n"
        "|   |-- ml_classifiers.py    # Task 2: SVM & Random Forest\n"
        "|   |-- utils.py             # Metrics & helpers\n"
        "|-- results/                 # Saved metrics & model"
    )

    pdf.sub_title("How to Run")
    pdf.code_block(
        "pip install -r requirements.txt\n"
        "python main.py"
    )

    # 8. Code appendix
    pdf.add_page()
    pdf.section_title("8. Appendix: Key Code Snippets")

    pdf.sub_title("Data Split (data_preparation.py)")
    pdf.code_block(
        "train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(\n"
        "    paths, labels, test_size=0.15, random_state=42, stratify=labels)\n"
        "train_paths, val_paths, train_labels, val_labels = train_test_split(\n"
        "    train_val_paths, train_val_labels, test_size=0.15/0.85,\n"
        "    random_state=42, stratify=train_val_labels)"
    )

    pdf.sub_title("CNN Model (neural_network.py)")
    pdf.code_block(
        "class GlaucomaCNN(nn.Module):\n"
        "    def __init__(self):\n"
        "        self.features = nn.Sequential(\n"
        "            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),\n"
        "            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),\n"
        "            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2))\n"
        "        self.classifier = nn.Sequential(\n"
        "            nn.Flatten(), nn.Linear(32768,128), nn.ReLU(),\n"
        "            nn.Dropout(0.5), nn.Linear(128,1))"
    )

    pdf.sub_title("SVM Classifier (ml_classifiers.py)")
    pdf.code_block(
        "scaler = StandardScaler()\n"
        "X_train = scaler.fit_transform(data['train']['X'])\n"
        "svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)\n"
        "svm_model.fit(X_train, y_train)"
    )

    pdf.sub_title("Random Forest (ml_classifiers.py)")
    pdf.code_block(
        "rf_model = RandomForestClassifier(\n"
        "    n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)\n"
        "rf_model.fit(X_train, y_train)"
    )

    pdf.sub_title("Metrics (utils.py)")
    pdf.code_block(
        "accuracy = np.mean(y_true == y_pred)\n"
        "error_rate = 1.0 - accuracy"
    )

    pdf.output(str(OUTPUT_PDF))
    print(f"PDF report saved to: {OUTPUT_PDF}")
    return OUTPUT_PDF


if __name__ == "__main__":
    build_pdf()
