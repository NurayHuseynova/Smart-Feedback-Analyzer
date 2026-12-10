# Smart Feedback Analyzer

**Azərbaycan dilində müştəri rəylərini analiz edən süni intellekt sistemi.**

## 1. Layihə haqqında

Smart Feedback Analyzer onlayn mağazalardan gələn müştəri rəylərini avtomatik analiz etmək üçün hazırlanmış AI əsaslı proqramdır.

Sistem istifadəçinin daxil etdiyi rəylərin emosional tonunu müəyyən edir və rəyin hansı mövzuya aid olduğunu göstərir.

Layihənin əsas məqsədi müştəri rəylərinin analizini sürətləndirmək və ümumi müştəri məmnuniyyətini statistik şəkildə qiymətləndirməkdir.

## 2. Əsas funksiyalar

- Rəy mətninin daxil edilməsi və analizi.
- Sentiment analizi: Positive, Neutral və Negative.
- Rəylərin mövzularının müəyyən edilməsi.
- Qiymət, xidmət, keyfiyyət və çatdırılma kateqoriyaları.
- CSV faylları vasitəsilə toplu analiz.
- Ümumi statistika və qrafiklər.
- Confidence score göstəricisi.
- JSON və CSV formatında nəticələrin yüklənməsi.
- Sarkazm və qarışıq rəylər üçün əlavə kontekst qaydaları.
- Azərbaycan dilində rəylərin analizi.

## 3. İstifadə olunan texnologiyalar

| Texnologiya | İstifadə məqsədi |
|---|---|
| Python | Əsas proqramlaşdırma dili |
| PyTorch | AI modelinin işlədilməsi |
| Hugging Face Transformers | Hazır AI modelinin yüklənməsi |
| XLM-RoBERTa | Sentiment analizi |
| Pandas | Məlumatların emalı |
| Scikit-learn | Modelin qiymətləndirilməsi |
| Streamlit | İstifadəçi interfeysi |
| Plotly | Statistik qrafiklər |

## 4. Model seçimi və səbəbi

Layihədə `LocalDoc/sentiment_analysis_azerbaijani` modelindən istifadə edilmişdir.

Bu model Azərbaycan dilində mətnlərin sentiment analizini aparmaq üçün hazırlanmış və XLM-RoBERTa arxitekturasına əsaslanan hazır modeldir.

Modelin seçilmə səbəbləri:

- Azərbaycan dilini dəstəkləməsi.
- Üç sentiment kateqoriyasını müəyyən etməsi.
- Hazır öyrədilmiş model olması.
- Hugging Face Transformers vasitəsilə Python layihəsinə inteqrasiya edilməsi.
- Xarici API açarı tələb etmədən lokal analiz imkanı.

Model: https://huggingface.co/LocalDoc/sentiment_analysis_azerbaijani

**Qeyd:** Modelin lisenziyası CC BY-NC 4.0 olaraq göstərilir. Kommersiya istifadəsi üçün ayrıca icazə və lisenziya şərtlərinin yoxlanılması tələb olunur.

## 5. Sistemin iş prinsipi

Sistemin işləmə ardıcıllığı:

1. İstifadəçi rəy mətnini daxil edir.
2. Mətn AI modelinə göndərilir.
3. Model sentiment nəticəsini və ehtimal göstəricisini hesablayır.
4. Əlavə kontekst qaydaları sarkazm və qarışıq rəyləri yoxlayır.
5. Mövzu müəyyənləşdirmə funksiyası rəyin aid olduğu kateqoriyaları tapır.
6. Nəticə interfeysdə və JSON formatında göstərilir.
7. Toplu analiz zamanı ümumi statistika və qrafiklər hazırlanır.

## 6. Sarkazm probleminin idarə edilməsi

Sentiment modelləri bəzən sarkazmı düzgün müəyyən edə bilmir.

Məsələn:

"Əla, sifarişim cəmi üç həftəyə gəldi."

Burada "Əla" sözü müsbət görünsə də, cümlənin ümumi mənası mənfidir.

Bu problemi azaltmaq üçün layihəyə əlavə kontekst qaydaları daxil edilmişdir.

Qaydalar aşağıdakı halları yoxlayır:

- Müsbət ifadə ilə uzun çatdırılma gecikməsinin ziddiyyəti.
- Müsbət ifadə ilə xidmət probleminin birlikdə işlənməsi.
- Eyni rəydə mənfi çatdırılma və müsbət məhsul keyfiyyətinin bildirilməsi.

Bu üsul hibrid yanaşmadır: hazır AI modeli və qaydalara əsaslanan əlavə analiz.

Qeyd: Qaydalar müəyyən edilmiş ifadələr əsasında işləyir və bütün sarkazm formalarını tanımaya bilər.

## 7. Test nəticələri

Model 20 əsas test nümunəsi ilə yoxlanılmışdır.

İlkin yoxlamada nəticə 18 düzgün cavab və 2 səhv cavab olmuş, dəqiqlik 90% təşkil etmişdir.

Əlavə kontekst qaydaları tətbiq edildikdən sonra həmin 20 nümunənin nəticəsi:

| Göstərici | Nəticə |
|---|---:|
| Test sayı | 20 |
| Düzgün proqnoz | 20 |
| Səhv proqnoz | 0 |
| Accuracy | 100% |
| Precision (macro avg) | 1.00 |
| Recall (macro avg) | 1.00 |
| F1-score (macro avg) | 1.00 |

### Əlavə yoxlama

Ayrıca 10 yeni nümunə ilə də yoxlama aparılmışdır.

İlk yoxlamada nəticə 9/10 (90%) olmuşdur. Bir səhv nümunəni aradan qaldırmaq üçün xidmətlə bağlı əlavə kontekst qaydası yaradılmışdır.

Düzəlişdən sonra həmin 10 nümunədə nəticə 10/10 olmuşdur.

**Qiymətləndirmə qeydi:** Əlavə 10 nümunədən biri qaydanın hazırlanması üçün istifadə edildiyindən sonrakı 100% nəticə müstəqil test nəticəsi hesab edilə bilməz. Bu göstəricilər kiçik, əl ilə hazırlanmış inkişaf testlərinə aiddir və ümumi model dəqiqliyini sübut etmir.

## 8. Layihənin qovluq strukturu

```text
Smart-Feedback-Analyzer/
│
├── app.py
├── sentiment.py
├── topics.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── data/
│   ├── test_reviews.csv
│   ├── validation_reviews.csv
│   ├── test_results.csv
│   └── validation_results.csv
│
└── tests/
    ├── test_model.py
    └── test_validation.py
```

## 9. Quraşdırılma və işə salınma

Əvvəlcə Python 3.14 və VS Code quraşdırılmalıdır.

Layihə qovluğunda terminal açın və aşağıdakı əmrləri ardıcıllıqla icra edin.

Virtual mühitin yaradılması:

```bash
py -3.14 -m venv .venv
```

Virtual mühitin aktivləşdirilməsi (Windows PowerShell):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Pip yenilənməsi:

```bash
python -m pip install --upgrade pip
```

Kitabxanaların quraşdırılması:

```bash
pip install -r requirements.txt
```

Proqramın işə salınması:

```bash
python -m streamlit run app.py
```

İlk işə salınma zamanı AI modeli Hugging Face platformasından yüklənir. Buna görə internet bağlantısı tələb olunur.

## 10. Testlərin aparılması

Əsas 20 test nümunəsini yoxlamaq üçün:

```bash
python tests/test_model.py
```

Əlavə 10 nümunəni yoxlamaq üçün:

```bash
python tests/test_validation.py
```

Test nəticələri `data` qovluğunda CSV faylları şəklində saxlanılır.

## 11. Məhdudiyyətlər və gələcək inkişaf

- Sarkazm qaydalarının daha genişləndirilməsi.
- Daha çox Azərbaycan dili test məlumatının əlavə edilməsi.
- Mövzu müəyyənləşdirmə sisteminin daha da təkmilləşdirilməsi.
- Yeni və müstəqil test məlumatları ilə modelin qiymətləndirilməsi.
- Confidence score göstəricisinin kalibrlənməsi.
- Daha çox sentiment və mövzu kateqoriyasının əlavə edilməsi.

## 12. Nəticə

Smart Feedback Analyzer layihəsi Azərbaycan dilində müştəri rəylərinin avtomatik analizini həyata keçirir.

Layihədə hazır süni intellekt modeli, qaydalara əsaslanan kontekst yoxlaması, mövzu müəyyənləşdirmə sistemi və statistik vizuallaşdırma bir interfeysdə birləşdirilmişdir.

Sistem həm tək rəylərin, həm də CSV faylı vasitəsilə çoxsaylı rəylərin analizini təmin edir.

Layihə süni intellekt, mətn analizi və məlumatların vizuallaşdırılması texnologiyalarının praktiki tətbiqini nümayiş etdirir.