"""Task 2: Machine Learning-based Glaucoma Classification (SVM & Random Forest)."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_preparation import prepare_ml_features, split_dataset
from utils import compute_metrics, print_metrics, save_results


def train_and_evaluate_svm() -> dict:
    """Train Support Vector Machine and evaluate on test set."""
    print("\n" + "=" * 50)
    print("TASK 2a: Support Vector Machine (SVM)")
    print("=" * 50)

    splits = split_dataset()
    print("\nPreparing features for SVM...")
    data = prepare_ml_features(splits)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(data["train"]["X"])
    X_test = scaler.transform(data["test"]["X"])
    y_train = data["train"]["y"]
    y_test = data["test"]["y"]

    print("Training SVM (this may take a few minutes)...")
    svm_model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
    svm_model.fit(X_train, y_train)

    y_pred = svm_model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    print_metrics("SVM - Test Results", metrics)
    save_results("SVM", metrics)
    return metrics


def train_and_evaluate_random_forest() -> dict:
    """Train Random Forest and evaluate on test set."""
    print("\n" + "=" * 50)
    print("TASK 2b: Random Forest")
    print("=" * 50)

    splits = split_dataset()
    print("\nPreparing features for Random Forest...")
    data = prepare_ml_features(splits)

    X_train = data["train"]["X"]
    X_test = data["test"]["X"]
    y_train = data["train"]["y"]
    y_test = data["test"]["y"]

    print("Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    print_metrics("Random Forest - Test Results", metrics)
    save_results("Random Forest", metrics)
    return metrics


def train_and_evaluate_ml() -> dict:
    """Run both SVM and Random Forest classifiers."""
    svm_metrics = train_and_evaluate_svm()
    rf_metrics = train_and_evaluate_random_forest()
    return {"svm": svm_metrics, "random_forest": rf_metrics}
