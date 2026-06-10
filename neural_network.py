"""Task 1: Neural Network-based Glaucoma Classification (PyTorch CNN)."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_preparation import IMAGE_SIZE, load_images, split_dataset
from utils import compute_metrics, print_metrics, results_dir, save_results


class GlaucomaCNN(nn.Module):
    """Convolutional Neural Network for glaucoma classification."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        flat_size = 128 * (IMAGE_SIZE[0] // 8) * (IMAGE_SIZE[1] // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def _to_tensor(images: np.ndarray) -> torch.Tensor:
    # (N, H, W, C) -> (N, C, H, W)
    return torch.from_numpy(images.transpose(0, 3, 1, 2))


def _run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device).unsqueeze(1)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(batch_x)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (preds == batch_y).sum().item()
            total += len(batch_x)

    return total_loss / total, correct / total


def train_and_evaluate_nn(epochs: int = 15, batch_size: int = 32) -> dict:
    """Train CNN on train set, validate, and evaluate on test set."""
    print("\n" + "=" * 50)
    print("TASK 1: Neural Network Classification")
    print("=" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    splits = split_dataset()
    print("\nLoading images for neural network...")
    X_train = _to_tensor(load_images(splits["train"]["paths"]))
    y_train = torch.tensor(splits["train"]["labels"], dtype=torch.float32)
    X_val = _to_tensor(load_images(splits["val"]["paths"]))
    y_val = torch.tensor(splits["val"]["labels"], dtype=torch.float32)
    X_test = _to_tensor(load_images(splits["test"]["paths"]))
    y_test = np.array(splits["test"]["labels"])

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(X_test, torch.tensor(y_test, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )

    model = GlaucomaCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(model)
    print("\nTraining neural network...")
    best_val_loss = float("inf")
    best_state = None
    patience = 3
    patience_counter = 0
    epochs_trained = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)
        epochs_trained = epoch
        print(
            f"Epoch {epoch}/{epochs} - "
            f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
            f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            preds = (torch.sigmoid(outputs) >= 0.5).cpu().numpy().astype(int).flatten()
            all_preds.extend(preds)

    y_pred = np.array(all_preds)
    metrics = compute_metrics(y_test, y_pred)
    print_metrics("Neural Network - Test Results", metrics)

    torch.save(model.state_dict(), results_dir() / "glaucoma_cnn_model.pt")
    save_results("Neural Network", metrics, {"epochs_trained": epochs_trained})

    return metrics
