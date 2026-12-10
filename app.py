
import json
import pandas as pd
import plotly.express as px
import streamlit as st

from sentiment import analyze_sentiment
from topics import detect_topics


st.set_page_config(
    page_title="Smart Feedback Analyzer",
    layout="wide"
)


def analyze_review(text):
    """Sentiment və mövzu analizini birləşdirir."""

    sentiment_result = analyze_sentiment(text)

    return {
        "text": text,
        "sentiment": sentiment_result["sentiment"],
        "model_sentiment": sentiment_result["model_sentiment"],
        "topics": detect_topics(text),
        "confidence": sentiment_result["confidence"],
        "rule_applied": sentiment_result["rule_applied"],
        "rule_reason": sentiment_result["rule_reason"]
    }


st.title("Smart Feedback Analyzer")

st.write(
    "Azərbaycan dilində müştəri rəylərini süni intellekt "
    "vasitəsilə analiz edən sistem."
)

tab1, tab2, tab3 = st.tabs([
    "Tək rəy analizi",
    "Toplu analiz",
    "Layihə haqqında"
])


# 1. TƏK RƏY ANALİZİ

with tab1:

    st.subheader("Müştəri rəyini daxil edin")

    review_text = st.text_area(
        "Rəy mətni:",
        placeholder="Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
        height=120
    )

    if st.button("Analiz et", type="primary"):

        if not review_text.strip():
            st.warning("Zəhmət olmasa, rəy daxil edin.")

        else:
            try:
                with st.spinner("Rəy analiz edilir..."):
                    result = analyze_review(review_text)

                st.session_state["single_result"] = result

            except Exception as error:
                st.error(f"Analiz zamanı xəta: {error}")

    if "single_result" in st.session_state:

        result = st.session_state["single_result"]

        st.divider()
        st.subheader("Analizin nəticəsi")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Yekun sentiment",
            result["sentiment"]
        )

        col2.metric(
            "AI modelinin ilkin cavabı",
            result["model_sentiment"]
        )

        col3.metric(
            "Model etibarlılığı",
            f'{result["confidence"]:.2%}'
        )

        st.write("**Müəyyən edilən mövzular:**")

        for topic in result["topics"]:
            st.write(f"- {topic}")

        if result["rule_applied"]:
            st.info(
                "Əlavə kontekst qaydası tətbiq edildi: "
                + str(result["rule_reason"])
            )
        else:
            st.success("Əlavə kontekst qaydası tətbiq edilmədi.")

        st.caption(
            "Etibarlılıq AI modelinin ilkin proqnozuna aiddir. "
            "Kontekst qaydası yekun sentimenti dəyişə bilər."
        )

        st.subheader("JSON nəticəsi")
        st.json(result)


# 2. TOPLU ANALİZ

with tab2:

    st.subheader("CSV faylı ilə toplu analiz")

    uploaded_file = st.file_uploader(
        "Rəylər olan CSV faylını yükləyin",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(
                uploaded_file,
                encoding="utf-8-sig"
            )

            if df.empty:
                st.warning("CSV faylı boşdur.")

            else:

                st.write("Yüklənmiş məlumatlar:")
                st.dataframe(df.head(), use_container_width=True)

                text_columns = [
                    column for column in df.columns
                    if pd.api.types.is_string_dtype(df[column])
                ]

                if not text_columns:
                    st.error("Mətn sütunu tapılmadı.")

                else:

                    default_column = next(
                        (
                            col for col in text_columns
                            if col.strip().lower() in [
                                "text",
                                "review",
                                "review_text",
                                "rəy",
                                "rey"
                            ]
                        ),
                        text_columns[0]
                    )

                    selected_column = st.selectbox(
                        "Rəylərin yerləşdiyi sütunu seçin:",
                        text_columns,
                        index=text_columns.index(default_column)
                    )

                    if st.button(
                        "Bütün rəyləri analiz et",
                        type="primary"
                    ):

                        reviews = [
                            str(value).strip()
                            for value in df[selected_column].dropna()
                            if str(value).strip()
                        ]

                        if not reviews:
                            st.warning("Analiz üçün rəy tapılmadı.")

                        else:

                            results = []
                            progress = st.progress(0)

                            with st.spinner("Rəylər analiz edilir..."):

                                for index, review in enumerate(reviews):

                                    try:
                                        result = analyze_review(review)

                                    except Exception as error:
                                        result = {
                                            "text": review,
                                            "sentiment": "Error",
                                            "model_sentiment": "Error",
                                            "topics": [],
                                            "confidence": None,
                                            "rule_applied": False,
                                            "rule_reason": str(error)
                                        }

                                    results.append(result)

                                    progress.progress(
                                        (index + 1) / len(reviews)
                                    )

                            st.session_state["batch_results"] = results

                            st.success(
                                f"{len(reviews)} rəy emal edildi."
                            )

        except Exception as error:
            st.error(f"CSV oxunarkən xəta: {error}")

    # Toplu analiz nəticələri

    if "batch_results" in st.session_state:

        results = st.session_state["batch_results"]

        results_df = pd.DataFrame(results)

        valid_df = results_df[
            results_df["sentiment"].isin(
                ["Positive", "Neutral", "Negative"]
            )
        ]

        st.divider()
        st.subheader("Ümumi statistika")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Ümumi rəy", len(results_df))

        col2.metric(
            "Positive",
            int((valid_df["sentiment"] == "Positive").sum())
        )

        col3.metric(
            "Neutral",
            int((valid_df["sentiment"] == "Neutral").sum())
        )

        col4.metric(
            "Negative",
            int((valid_df["sentiment"] == "Negative").sum())
        )

        if not valid_df.empty:

            sentiment_counts = (
                valid_df["sentiment"]
                .value_counts()
                .reindex(
                    ["Positive", "Neutral", "Negative"],
                    fill_value=0
                )
                .rename_axis("Ton")
                .reset_index(name="Say")
            )

            st.subheader("Sentiment bölgüsü")

            fig = px.pie(
                sentiment_counts,
                names="Ton",
                values="Say",
                title="Müştəri rəylərinin ton üzrə bölgüsü"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            topic_counts = (
                valid_df.explode("topics")["topics"]
                .value_counts()
                .drop(
                    index="Müəyyən edilmədi",
                    errors="ignore"
                )
                .rename_axis("Mövzu")
                .reset_index(name="Say")
            )

            if not topic_counts.empty:

                st.subheader("Ən çox qeyd olunan mövzular")

                topic_fig = px.bar(
                    topic_counts,
                    x="Mövzu",
                    y="Say",
                    text="Say"
                )

                st.plotly_chart(
                    topic_fig,
                    use_container_width=True
                )

        st.subheader("Bütün analiz nəticələri")

        display_df = results_df.copy()

        display_df["topics"] = display_df["topics"].apply(
            lambda x: ", ".join(x)
        )

        st.dataframe(
            display_df,
            use_container_width=True
        )

        # Nəticələrin yüklənməsi

        csv_data = display_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        json_data = json.dumps(
            results,
            ensure_ascii=False,
            indent=2
        ).encode("utf-8")

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "CSV nəticəsini yüklə",
                data=csv_data,
                file_name="analysis_results.csv",
                mime="text/csv"
            )

        with col2:
            st.download_button(
                "JSON nəticəsini yüklə",
                data=json_data,
                file_name="analysis_results.json",
                mime="application/json"
            )


# 3. LAYİHƏ HAQQINDA

with tab3:

    st.subheader("Smart Feedback Analyzer")

    st.write("""
    Smart Feedback Analyzer müştəri rəylərini avtomatik
    analiz etmək üçün hazırlanmış süni intellekt sistemidir.

    Əsas funksiyalar:

    - Rəylərin sentiment analizini aparmaq.
    - Positive, Neutral və Negative nəticələrini müəyyən etmək.
    - Qiymət, xidmət, keyfiyyət və çatdırılma mövzularını tapmaq.
    - Sarkazm və qarışıq rəylər üçün kontekst qaydaları tətbiq etmək.
    - CSV fayllarını toplu analiz etmək.
    - Ümumi statistika və qrafiklər yaratmaq.
    - Nəticələri JSON və CSV formatında təqdim etmək.

    İstifadə edilən texnologiyalar:

    - Python
    - Hugging Face Transformers
    - PyTorch
    - Pandas
    - Streamlit
    - Plotly
    - Scikit-learn
    """)
