
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from sentiment import analyze_sentiment


def main():
    data_path = PROJECT_DIR / "data" / "validation_reviews.csv"

    if not data_path.exists():
        raise FileNotFoundError("validation_reviews.csv tapılmadı.")

    df = pd.read_csv(data_path, encoding="utf-8")

    predictions = []
    confidences = []

    print("\n===== YENİ MƏLUMATLARLA YOXLAMA =====\n")

    for index, row in df.iterrows():
        result = analyze_sentiment(str(row["text"]))

        predicted = result["sentiment"]
        expected = str(row["expected_sentiment"]).strip()

        predictions.append(predicted)
        confidences.append(result["confidence"])

        status = "DOĞRU" if predicted == expected else "SƏHV"

        print(f"Test {index + 1}: {status}")
        print(f"Rəy: {row['text']}")
        print(f"Gözlənilən: {expected}")
        print(f"Modelin cavabı: {predicted}")
        print(f"Etibarlılıq: {result['confidence']:.4f}")
        print("-" * 50)

    actual = df["expected_sentiment"].str.strip().tolist()

    accuracy = accuracy_score(actual, predictions)

    print("\n===== YEKUN NƏTİCƏ =====")
    print(f"Test sayı: {len(df)}")
    print(f"Düzgün cavab: {sum(a == p for a, p in zip(actual, predictions))}")
    print(f"Səhv cavab: {sum(a != p for a, p in zip(actual, predictions))}")
    print(f"Accuracy: {accuracy:.2%}")

    print("\n===== CLASSIFICATION REPORT =====")

    print(
        classification_report(
            actual,
            predictions,
            labels=["Negative", "Neutral", "Positive"],
            zero_division=0
        )
    )

    print("\n===== CONFUSION MATRIX =====")

    print(
        confusion_matrix(
            actual,
            predictions,
            labels=["Negative", "Neutral", "Positive"]
        )
    )

    results = df.copy()
    results["predicted_sentiment"] = predictions
    results["confidence"] = confidences
    results["correct"] = [
        a == p for a, p in zip(actual, predictions)
    ]

    results.to_csv(
        PROJECT_DIR / "data" / "validation_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nNəticələr validation_results.csv faylında saxlanıldı.")


if __name__ == "__main__":
    main()
