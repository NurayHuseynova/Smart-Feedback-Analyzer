
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Əsas layihə qovluğunu Python-a tanıdırıq
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from sentiment import analyze_sentiment


def main():
    data_path = PROJECT_DIR / "data" / "test_reviews.csv"

    if not data_path.exists():
        raise FileNotFoundError("test_reviews.csv faylı tapılmadı.")

    df = pd.read_csv(data_path, encoding="utf-8")

    required_columns = {"text", "expected_sentiment"}

    if not required_columns.issubset(df.columns):
        raise ValueError("CSV faylında lazımi sütunlar yoxdur.")

    predictions = []
    confidences = []

    print("\n===== MODELİN TEST EDİLMƏSİ =====\n")

    for index, row in df.iterrows():
        result = analyze_sentiment(str(row["text"]))

        predicted = result["sentiment"]
        expected = str(row["expected_sentiment"]).strip()
        confidence = result["confidence"]

        predictions.append(predicted)
        confidences.append(confidence)

        status = "DOĞRU" if predicted == expected else "SƏHV"

        print(f"Test {index + 1}: {status}")
        print(f"Rəy: {row['text']}")
        print(f"Gözlənilən: {expected}")
        print(f"Modelin cavabı: {predicted}")
        print(f"Etibarlılıq: {confidence:.4f}")
        print("-" * 50)

    actual = df["expected_sentiment"].str.strip().tolist()

    accuracy = accuracy_score(actual, predictions)

    correct = sum(
        expected == predicted
        for expected, predicted in zip(actual, predictions)
    )

    print("\n===== ÜMUMİ NƏTİCƏ =====")
    print(f"Test sayı: {len(df)}")
    print(f"Düzgün proqnoz: {correct}")
    print(f"Səhv proqnoz: {len(df) - correct}")
    print(f"Accuracy: {accuracy:.2%}")

    print("\n===== PRECISION, RECALL VƏ F1 =====")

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
        expected == predicted
        for expected, predicted in zip(actual, predictions)
    ]

    output_path = PROJECT_DIR / "data" / "test_results.csv"

    results.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nNəticələr saxlanıldı: {output_path}")


if __name__ == "__main__":
    main()
