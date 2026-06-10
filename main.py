#!/usr/bin/env python3
"""
Task 1: Neural Network-based classification
Task 2: Machine Learning-based classification (SVM & Random Forest)
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ml_classifiers import train_and_evaluate_ml
from neural_network import train_and_evaluate_nn


def main():
    parser = argparse.ArgumentParser(
        description="Glaucoma Classification Mini Project"
    )
    parser.add_argument(
        "--task",
        choices=["all", "nn", "ml"],
        default="all",
        help="Which task to run: nn (neural network), ml (SVM+RF), or all",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of training epochs for neural network",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for neural network training",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("  GLAUCOMA CLASSIFICATION MINI PROJECT")
    print("  Summer Internship Program")
    print("=" * 50)

    results = {}

    if args.task in ("all", "nn"):
        results["neural_network"] = train_and_evaluate_nn(
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

    if args.task in ("all", "ml"):
        results["machine_learning"] = train_and_evaluate_ml()

    print("\n" + "=" * 50)
    print("  ALL TASKS COMPLETED")
    print("=" * 50)
    print("\nResults saved to: glaucoma_classification/results/")
    return results


if __name__ == "__main__":
    main()
