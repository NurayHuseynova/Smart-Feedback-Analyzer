
TOPIC_KEYWORDS = {
    "Qiymət": [
        "qiymət", "qiymet", "bahalı", "baha",
        "ucuz", "endirim", "ödəniş", "odenis", "pul"
    ],

    "Xidmət": [
        "xidmət", "xidmet", "personal", "işçi",
        "isci", "satıcı", "satici", "dəstək",
        "destek", "kobud", "nəzakət",
        "zəng", "cavab", "cavabsız"
    ],

    "Keyfiyyət": [
        "keyfiyyət", "keyfiyyet", "məhsul",
        "mehsul", "xarab", "qırıq", "qiriq",
        "işləmir", "islemir", "material", "davamlı"
    ],

    "Çatdırılma": [
        "çatdır", "catdir", "gecik", "kuryer",
        "sifariş", "sifaris", "gətir", "getir",
        "bağlama", "baglama", "poçt", "poct"
    ]
}


def detect_topics(text):
    """Rəyin mövzusunu açar sözlər əsasında müəyyən edir."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Rəy mətni boş ola bilməz.")

    text = text.lower()

    detected_topics = []

    for topic, keywords in TOPIC_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                detected_topics.append(topic)
                break

    if not detected_topics:
        return ["Müəyyən edilmədi"]

    return detected_topics


if __name__ == "__main__":

    review = "Əla xidmət imiş, zənglərimə heç kim cavab vermədi."

    print("Rəy:", review)
    print("Mövzular:", detect_topics(review))
