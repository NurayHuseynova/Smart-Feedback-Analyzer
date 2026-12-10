
import torch
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "LocalDoc/sentiment_analysis_azerbaijani"

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


@lru_cache(maxsize=1)
def load_model():
    """AI modelini yalnız bir dəfə yükləyir."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    return tokenizer, model


def apply_context_rules(text, model_sentiment):
    """Sarkazm, xidmət problemi və qarışıq rəyləri yoxlayır."""

    normalized = text.lower()

    # Müsbət ifadələrin müəyyən edilməsi
    positive_words = [
        "əla", "super", "möhtəşəm", "əladır"
    ]

    has_positive_word = any(
        word in normalized for word in positive_words
    )

    # 1. Xidmətlə bağlı sarkazmın müəyyən edilməsi
    negative_service_issue = any(
        phrase in normalized
        for phrase in [
            "heç kim cavab vermədi",
            "cavab vermədi",
            "cavab vermirlər",
            "zənglərimə cavab yoxdur",
            "zənglərə cavab yoxdur",
            "zənglərimə cavab vermədilər"
        ]
    )

    if has_positive_word and negative_service_issue:
        return (
            "Negative",
            "Müsbət ifadə ilə xidmət problemi ziddiyyət təşkil edir."
        )

    # 2. Uzun çatdırılma gecikməsində sarkazmın müəyyən edilməsi
    has_long_delay = (
        "cəmi" in normalized
        and any(
            word in normalized
            for word in ["həftə", "ay"]
        )
    )

    has_order_context = any(
        word in normalized
        for word in ["sifariş", "çatdır", "gəldi"]
    )

    if has_positive_word and has_long_delay and has_order_context:
        return (
            "Negative",
            "Müsbət ifadə ilə uzun gecikmə ziddiyyət təşkil edir."
        )

    # 3. Qarışıq sentimentin müəyyən edilməsi
    delivery_is_negative = any(
        word in normalized
        for word in ["gecik", "gec gəldi", "gec çat"]
    )

    quality_is_positive = any(
        word in normalized
        for word in [
            "keyfiyyətli",
            "keyfiyyəti yaxşı",
            "məhsul yaxşı"
        ]
    )

    has_contrast = any(
        word in normalized
        for word in ["amma", "lakin", "ancaq"]
    )

    if (
        delivery_is_negative
        and quality_is_positive
        and has_contrast
    ):
        return (
            "Neutral",
            "Rəydə həm mənfi, həm də müsbət fikir var."
        )

    return model_sentiment, None


def analyze_sentiment(text):
    """Rəyin tonunu və etibarlılığını müəyyən edir."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Analiz üçün rəy mətni daxil edilməlidir.")

    tokenizer, model = load_model()

    inputs = tokenizer(
        text.strip(),
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)

    confidence, predicted_class = torch.max(
        probabilities, dim=1
    )

    model_sentiment = LABELS[predicted_class.item()]

    final_sentiment, reason = apply_context_rules(
        text,
        model_sentiment
    )

    return {
        "text": text,
        "sentiment": final_sentiment,
        "model_sentiment": model_sentiment,
        "confidence": round(confidence.item(), 4),
        "rule_applied": reason is not None,
        "rule_reason": reason
    }


if __name__ == "__main__":

    test_texts = [
        "Əla, sifarişim cəmi üç həftəyə gəldi.",
        "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
        "Əla xidmət imiş, zənglərimə heç kim cavab vermədi."
    ]

    for text in test_texts:
        result = analyze_sentiment(text)

        print("\nRəy:", result["text"])
        print("AI modelinin ilkin cavabı:", result["model_sentiment"])
        print("Yekun nəticə:", result["sentiment"])
        print("Etibarlılıq:", result["confidence"])
        print("Qayda tətbiq edilib:", result["rule_applied"])
        print("Səbəb:", result["rule_reason"])
