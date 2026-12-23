# ABD Cell2Cell Operatöründe Müşteri Kaybı Tahmini

## İnteraktif demo

Streamlit uygulamasında gerçek bir örnek abone seçip beş kullanım özelliğini değiştirerek tahmin skorunu deneyebilirsiniz. Ayrı sekmelerde veriyi keşfedip model metrikleri ve karışıklık matrisini görebilirsiniz.

## Veri kaynağı

Cell2Cell veri seti, ABD kablosuz operatörü Cell2Cell’in abone kayıtlarından oluşur ve Duke Üniversitesi Teradata Center’ın churn modelleme turnuvası için yayımlanmıştır. Veri kökeni, değişken grupları ve boyut bilgileri [Empulse veri açıklamasında](https://empulse.readthedocs.io/en/stable/guide/datasets/cell2cell.html) belgelenmiştir. Orijinal dağıtım noktası artık aktif değildir; bu projede aynı eğitim CSV’si [açık GitHub aynasından](https://github.com/dilayapici/Customer-Churn-Analysis/blob/main/cell2celltrain.csv) alınmıştır.

Ham dosyada 51.047 kayıt bulunur. `MonthlyRevenue` eksik olan 156 satır çıkarıldı ve 50.891 kayıt analiz edildi. Müşteri kimliği ile `RetentionCalls`, `RetentionOffersAccepted` ve `MadeCallToRetentionTeam` alanları olası hedef sızıntısını önlemek için model girdilerinden çıkarıldı.

## Yöntem

- Stratified %80 eğitim / %20 test ayrımı (`random_state=42`)
- Lojistik Regresyon ve Random Forest karşılaştırması
- Sayısal değişkenleri medyanla tamamlama ve ölçekleme
- Kategorik değişkenleri One-Hot Encoding ile dönüştürme
- Accuracy, precision, recall, F1, ROC-AUC ve confusion matrix raporlama

## Çalıştırma

Uygulamayı başlatmak için:

```bash
.venv/bin/streamlit run app.py
```

Tarayıcıda `http://localhost:8501` adresini açın. İlk açılışta iki model eğitilir; sonrasında risk simülatörü, veri keşfi ve model sonuçları arasında geçiş yapabilirsiniz.

`churn_analysis.py` aynı modellerin terminal raporunu üretir. Uygulama ilk çalıştırmada `data/Cell2Cell-train.csv` dosyası yoksa açık GitHub aynasından otomatik indirir. CSV, müşteri kayıtları içerdiği için bu depoya eklenmez. Veri kökeni için yukarıdaki kaynak bağlantılarına bakın.
