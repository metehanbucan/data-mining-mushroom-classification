# BLG452 Veri Madenciliği — Sunum ve Kod Anlatım Rehberi

Bu doküman, [metehan_bucan_dm_kod.ipynb](file:///c:/Users/meteh/Desktop/data-mining-mushroom-classification/metehan_bucan_dm_kod.ipynb) dosyasındaki **her bir kod hücresini satır satır anlaman**, arkasındaki veri madenciliği mantığını kavramana ve sunum sırasında hocadan gelebilecek teknik sorulara özgüvenle cevap vermene yardımcı olmak için hazırlanmıştır.

---

## 1. Projenin Büyük Resmi (Uçtan Uca İş Akışı)

Sunuma başlamadan önce tüm notebook'un izlediği mantıksal sırayı tek bakışta görmek işini çok kolaylaştırır:

**Uçtan Uca Veri Madenciliği Süreci:**

1. **Veri Okuma:** 8.124 satır, 23 sütun (1 hedef + 22 özellik)
2. **Keşifsel Veri Analizi (EDA):** Sınıf dengesi, `?` eksik değerleri ve sabit `veil-type` sütunu
3. **Veri Ön İşleme:** `veil-type` silinir, `?` değeri `missing` yapılır, `p` sınıfı `1` olarak kodlanır
4. **Tabakalı Bölme:** %80 Eğitim (6.499) / %20 Test (1.625)
5. **One-Hot Encoding:** Sadece eğitimde `fit` edilir; 21 sütun 116 sütuna dönüşür
6. **Model Eğitimi + 5-Katlı CV:** Karar Ağaçları, Rasgele Ormanlar, Naive Bayes, KNN
7. **Değerlendirme:** Karmaşıklık Matrisleri, Accuracy, Precision, Recall, F1 ve süreler
8. **Derinlemesine Analiz:** Öznitelik önemi, ağaç kuralları, `k` duyarlılığı ve `GaussianNB` kontrolü

**Önerilen 7-8 Dakikalık Sunum Akışı:**
1. **Giriş (1 dk):** Problemin tanımı (yenilebilir vs. zehirli mantar sınıflandırması) ve veri seti tanıtımı.
2. **EDA & Ön İşleme (1.5 dk):** `veil-type` neden çıkarıldı, `?` neden `"missing"` oldu, neden `p=1`, neden tabakalı bölme ve One-Hot Encoding?
3. **Modeller & Eğitim (1.5 dk):** Seçilen 4 algoritma, parametreleri ve 5-katlı çapraz doğrulama.
4. **Sonuçlar & Karşılaştırma (2 dk):** Karmaşıklık matrisleri, metrik tablosu, eğitim/tahmin süreleri.
5. **Derinlemesine Analiz & Sonuç (1.5 dk):** En önemli özellikler (`odor` vb.), karar ağacı derinliği, Naive Bayes'in neden düşük kaldığı ve en iyi model seçimi (Random Forest).

---

## 2. Hücre Hücre, Satır Satır Kod Anlatımı

---

### Bölüm 1: Kütüphanelerin Yüklenmesi ve Veri Setinin Okunması (Kod Hücresi 1)

#### Bu hücre ne yapıyor?
Projede kullanılacak Python kütüphanelerini içe aktarır, grafik ayarlarını yapar, grafiklerin kaydedileceği `figures` klasörünü oluşturur ve `mushrooms.csv` veri setini Pandas DataFrame olarak yükler.

#### Kodun Satır Satır Açıklaması

- **Temel Kütüphaneler:**
  - `os`: Dosya/klasör var mı kontrolü (`os.path.exists`) ve klasör oluşturma (`os.makedirs`) için.
  - `time`: Modellerin eğitim ve tahmin sürelerini milisaniye cinsinden ölçmek için (`time.perf_counter()`).
  - `warnings`: Çıktıyı kirleten gereksiz uyarı mesajlarını gizlemek için (`warnings.filterwarnings("ignore")`).
  - `numpy` & `pandas`: Sayısal dizi/matris işlemleri (`numpy`) ve tablo/veri çerçevesi işlemleri (`pandas`).
  - `matplotlib.pyplot` & `seaborn`: Grafik çizimi ve görselleştirme.

- **Scikit-Learn (`sklearn`) Modülleri:**
  - `train_test_split`: Veriyi eğitim ve test olarak böler.
  - `StratifiedKFold`, `cross_val_score`: 5-katlı tabakalı çapraz doğrulama için.
  - `OneHotEncoder`: Kategorik metin değerlerini makine öğrenmesi modellerinin anlayacağı 0 ve 1'lerden oluşan sayısal sütunlara dönüştürür.
  - `DecisionTreeClassifier`, `export_text`: Karar Ağacı modeli ve ağacın kurallarını metin olarak yazdırma aracı.
  - `RandomForestClassifier`: Rasgele Orman modeli.
  - `MultinomialNB`, `GaussianNB`: Naive Bayes modelleri.
  - `KNeighborsClassifier`: K-En Yakın Komşu (KNN) modeli.
  - `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`: Model başarı ölçüm metrikleri.

- **Görsel Ayarlar ve Klasör Oluşturma:**
  - `sns.set_theme(style="whitegrid", palette="Set2")`: Tüm grafiklerde temiz, ızgaralı ve tutarlı renk paleti kullanır.
  - `plt.rcParams[...]`: Grafik çözünürlüğü (`dpi=120`) ve başlık/eksen yazı boyutlarını standartlaştırır.
  - `os.makedirs("figures", exist_ok=True)`: `figures` klasörü yoksa oluşturur; zaten varsa hata vermez (`exist_ok=True`).

- **Veri Setini Okuma (Fallback / Yedekli Yapı):**
  ```python
  if os.path.exists("mushrooms.csv"):
      df = pd.read_csv("mushrooms.csv")
  else:
      uci_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data"
      df = pd.read_csv(uci_url, header=None, names=COLUMNS)
      df.to_csv("mushrooms.csv", index=False)
  ```
  - Bilgisayarda `mushrooms.csv` varsa direkt yerelden okur. Yoksa UCI Machine Learning Repository adresinden otomatik indirir, `COLUMNS` listesindeki sütun isimlerini atar (`header=None` çünkü ham UCI dosyasında başlık satırı yoktur) ve bir sonraki çalıştırmada hızlı açılsın diye `mushrooms.csv` olarak kaydeder.
  - `df.shape` çıktısı: **8.124 satır, 23 sütun** (1 hedef değişken `class` + 22 mantar özelliği).
  - `df.head()`: İlk 5 satırı tablo halinde gösterir.

> **🎤 Sunumda Nasıl Anlatmalısın?**
> *"İlk adımda veri işleme, görselleştirme ve scikit-learn kütüphanelerimizi yükledik. Veri setimiz UCI deposundaki 8.124 gözlem ve 22 kategorik özellikten oluşan klasik Mushroom veri seti. Kodu taşınabilir kılmak için dosya yerelde yoksa doğrudan UCI'dan indirip kaydedecek bir yapı kurduk."*

---

### Bölüm 2: Keşifsel Veri Analizi — EDA (Kod Hücresi 2 ve 3)

#### Kod Hücresi 2: Veri Kalitesi Kontrolleri
- `df.dtypes.value_counts()`: Tüm 23 sütunun veri tipinin `object` (metin/kategorik) olduğunu doğrular. Yani hiç sayısal özellik yok!
- `df.isnull().sum().sum()`: Standart `NaN` (boş) hücre sayısı **0** çıkar.
- `df.duplicated().sum()`: Birebir tekrar eden (kopya) satır sayısı **0** çıkar.
- **Gizli Eksik Değer (`?`) Kontrolü:**
  ```python
  qmark_counts = {col: int((df[col] == "?").sum()) for col in df.columns if (df[col] == "?").sum() > 0}
  ```
  - Pandas `NaN` görmese de UCI veri setlerinde eksik veriler bazen `"?"` karakteriyle kodlanır. Bu sözlük üreteci (dictionary comprehension) her sütunda `"?"` sayısını sayar.
  - **Bulgu:** Yalnızca `stalk-root` (sap kökü) sütununda **2.480 adet `?`** vardır (tüm verinin **%30.53**'ü).
- **Sabit (Sıfır Varyanslı) Sütun Kontrolü:**
  ```python
  constant_cols = [col for col in df.columns if df[col].nunique() == 1]
  ```
  - `nunique()` bir sütundaki benzersiz değer sayısını verir. Eğer `1` ise tüm satırlarda aynı değer var demektir.
  - **Bulgu:** `veil-type` (örtü tipi) sütunu 8.124 satırın tamamında sadece `'p'` değerini alır. Bilgi taşımadığı için gereksizdir.
- **`cardinality` Tablosu:** Her özelliğin kaç farklı kategori aldığını (örneğin `gill-color` 12 farklı renk, `odor` 9 farklı koku, `bruises` 2 değer) ve ilk 6 örnek değerini özetler.

#### Kod Hücresi 3: Hedef Değişken ve Koku (`odor`) Görselleştirmesi
- `fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))`: Yan yana 1 satır, 2 sütundan oluşan bir grafik alanı açar (`axes[0]` sol, `axes[1]` sağ grafik).
- **Sol Grafik (`axes[0]`):**
  - `df["class"].value_counts()` ile yenilebilir (`e`: 4.208, **%51.80**) ve zehirli (`p`: 3.916, **%48.20**) sayılarını çubuk grafik olarak çizer.
  - **Neden önemli?** Sınıflar neredeyse yarı yarıya dengelidir! Dengesiz (imbalanced) bir veri seti olmadığı için Accuracy metriği de güvenilir bir göstergedir.
  - `for bar in bars:` döngüsü her çubuğun tepesine tam sayıyı ve yüzdesini yazar.
- **Sağ Grafik (`axes[1]`):**
  - `odor_map`: Tek harflik kodları (`n`, `f`, `a` vb.) anlaşılır Türkçe etiketlere çevirir.
  - `pd.crosstab(df["odor"].map(odor_map), df["class"])[["e", "p"]]`: Her koku türü için kaç tane yenilebilir (`e`), kaç tane zehirli (`p`) mantar olduğunu çapraz tablo olarak hesaplar.
  - `sort_values("total", ascending=True)`: Grafikte en çok görülen koku en üstte dursun diye toplama göre sıralar.
  - `plot(kind="barh", stacked=True)`: Yatay yığılmış (stacked) çubuk grafik çizer.
  - **Kritik Bulgu:** Kötü (`f`), balıksı (`y`), baharatlı (`s`), keskin (`p`), kreozot (`c`) ve küflü (`m`) kokular neredeyse **%100 zehirli**; badem (`a`) ve anason (`l`) **%100 yenilebilir**! Sadece kokusuz (`n`) mantarlarda karışıklık var (çoğu yenilebilir ama az bir kısmı zehirli).
- `plt.savefig("figures/eda_overview.png", ...)`: Grafiği raporda ve sunumda kullanmak üzere yüksek çözünürlükle kaydeder.

> **🎤 Sunumda Nasıl Anlatmalısın?**
> *"Keşifsel veri analizinde üç kritik bulguya ulaştık: Birincisi, hedef sınıflarımız %51.8 yenilebilir ve %48.2 zehirli olarak oldukça dengeli. İkincisi, standart NaN değeri yok ama `stalk-root` sütununda %30.5 oranında soru işareti ile kodlanmış eksik veri ve `veil-type` sütununda tüm satırlarda tek bir sabit değer (`p`) tespit ettik. Üçüncüsü, sağdaki grafikte görüldüğü gibi koku (`odor`) özelliği tek başına bile sınıfları çok keskin biçimde ayırabiliyor."*

---

### Bölüm 3: Veri Ön İşleme ve Tabakalı Örnekleme (Kod Hücresi 4)

#### Bu hücre ne yapıyor?
Veriyi modellemeye hazır hale getirir: gereksiz sütunu atar, eksik değerleri yönetir, hedefi sayısallaştırır, veriyi %80-%20 böler ve One-Hot Encoding uygular.

#### Kodun Satır Satır Açıklaması

1. **Özellikler (`X`) ve Hedef (`y`) Ayrımı:**
   ```python
   X = df.drop(columns=["class", "veil-type"]).copy()
   X["stalk-root"] = X["stalk-root"].replace("?", "missing")
   y = (df["class"] == "p").astype(int)  # 1: Zehirli (p), 0: Yenilebilir (e)
   ```
   - `veil-type` sıfır varyanslı olduğu için çıkarıldı (22 özellik -> **21 özellik** kaldı).
   - `stalk-root` içindeki `"?"` değerleri silinmedi; `"missing"` adında ayrı bir kategoriye dönüştürüldü.
     - **Neden silmedik?** Verinin %30.5'ini silmek ciddi bilgi kaybıdır. Ayrıca bir mantarda sap kökünün ölçülemiyor/eksik olması tek başına sınıflandırma için anlamlı bir örüntü taşıyabilir.
   - `y = (df["class"] == "p").astype(int)`: Zehirli mantarlar **`1` (Pozitif Sınıf)**, yenilebilirler **`0` (Negatif Sınıf)** yapıldı.
     - **Neden zehirli = 1?** Gıda güvenliğinde en ölümcül hata, zehirli bir mantara "yenilebilir" demektir (False Negative). Zehirliyi pozitif sınıf (`1`) yaparak **Recall** (zehirli mantarları yakalama oranı) ve **FN (Kaçırılan Zehirli)** metriklerini doğrudan takip edebiliriz.

2. **Tabakalı Örnekleme (Stratified Sampling):**
   ```python
   X_train_raw, X_test_raw, y_train, y_test = train_test_split(
       X, y, test_size=0.20, random_state=42, stratify=y
   )
   ```
   - `test_size=0.20`: %80 eğitim (6.499 örnek), %20 test (1.625 örnek).
   - `random_state=42`: Kodu her çalıştırdığımızda aynı bölünmeyi elde etmek için (tekrarlanabilirlik / reproducibility).
   - `stratify=y`: Eğitim ve test kümelerindeki zehirli/yenilebilir oranının ana veri setiyle birebir aynı kalmasını garanti eder.
   - **Doğrulama (`split_summary` tablosu):**
     - Tüm Veri: %48.20 zehirli (3.916 / 8.124)
     - Eğitim (%80): %48.21 zehirli (3.133 / 6.499)
     - Test (%20): %48.18 zehirli (783 / 1.625)

3. **One-Hot Encoding ve Veri Sızıntısının (Data Leakage) Önlenmesi:**
   ```python
   encoder = OneHotEncoder(handle_unknown="ignore")
   X_train = encoder.fit_transform(X_train_raw).toarray()
   X_test = encoder.transform(X_test_raw).toarray()
   feature_names = encoder.get_feature_names_out(X.columns)
   ```
   - **Neden One-Hot Encoding?** Renk, koku, şapka şekli gibi özellikler **sırasız (nominal)** kategorilerdir. Eğer `LabelEncoder` kullanıp `kırmızı=0, sarı=1, beyaz=2` deseydik, KNN gibi mesafe temelli modeller "beyaz, kırmızıdan büyüktür" veya "sarı, kırmızı ile beyazın ortasındadır" gibi yanlış matematiksel varsayımlar yapardı. One-Hot Encoding her kategori için 0/1 sütunu açarak bu hatayı önler.
   - **Neden önce `train_test_split`, sonra `fit_transform`?** `encoder.fit_transform(X_train_raw)` sadece eğitim verisindeki kategorileri öğrenir; test verisine sadece `transform` uygulanır. Tüm veriye bölmeden önce `fit` uygulamak **veri sızıntısı (data leakage)** yaratır.
   - `handle_unknown="ignore"`: Test setinde eğitimde hiç görülmemiş bir kategori çıkarsa programın çökmesini engeller (tüm ilgili sütunlara 0 yazar).
   - `.toarray()`: `OneHotEncoder` varsayılan olarak seyrek matris (sparse matrix) döndürür; `GaussianNB` gibi bazı modeller yoğun (dense) NumPy dizisi istediği için `.toarray()` ile dönüştürülmüştür.
   - **Sonuç Boyut:** 21 kategorik sütun, tüm alt kategorileri açılınca **116 binary (0/1) özniteliğe** dönüşür: `X_train: (6499, 116)`, `X_test: (1625, 116)`.

> **🎤 Sunumda Nasıl Anlatmalısın?**
> *"Ön işleme aşamasında sabit `veil-type` sütununu çıkardık, `stalk-root`'taki `?` değerlerini veri kaybı yaşamamak için `'missing'` kategorisine çevirdik ve zehirli mantarları yakalamak hayati olduğu için zehirli sınıfı 1 olarak kodladık. Veriyi tabakalı örnekleme ile %80-%20 böldükten sonra, veri sızıntısını önlemek için One-Hot Encoding işlemini yalnızca eğitim kümesi üzerinde fit edip test kümesine uyguladık. Böylece 21 kategorik özellik 116 ikili özniteliğe dönüştü."*

---

### Bölüm 4: Dört Sınıflandırma Modelinin Eğitilmesi ve Değerlendirilmesi (Kod Hücresi 5)

#### Bu hücre ne yapıyor?
4 farklı algoritmayı tanımlar, her birini eğitim verisiyle eğitir, eğitim ve tahmin sürelerini ölçer, 5-katlı tabakalı çapraz doğrulama uygular ve test seti üzerinde tüm başarı metriklerini hesaplayıp `results_df` tablosunda toplar.

#### Kodun Satır Satır Açıklaması

1. **Modellerin Tanımlanması:**
   ```python
   models = {
       "Karar Ağaçları": DecisionTreeClassifier(criterion="gini", random_state=42),
       "Rasgele Ormanlar": RandomForestClassifier(n_estimators=100, random_state=42),
       "Naive Bayes": MultinomialNB(alpha=1.0),
       "K-en yakın komşu": KNeighborsClassifier(n_neighbors=5, metric="euclidean"),
   }
   ```
   - `DecisionTreeClassifier(criterion="gini", random_state=42)`: Dallanmaları **Gini safsızlığına** göre seçen karar ağacı.
   - `RandomForestClassifier(n_estimators=100, random_state=42)`: 100 farklı karar ağacının çoğunluk oylamasıyla karar veren topluluk (ensemble) modeli.
   - `MultinomialNB(alpha=1.0)`: One-Hot kodlanmış ayrık (0/1) veriler için uygun Naive Bayes türü. `alpha=1.0` **Laplace düzeltmesi (smoothing)** uygular; eğitim setinde hiç görülmeyen bir kategori olasılığının 0 olup tüm çarpımı sıfırlamasını engeller.
   - `KNeighborsClassifier(n_neighbors=5, metric="euclidean")`: 116 boyutlu uzayda Öklid mesafesine göre en yakın 5 komşuya bakıp çoğunluk sınıfını seçen model.

2. **5-Katlı Tabakalı Çapraz Doğrulama Ayarı:**
   ```python
   cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
   ```
   - Eğitim setini (6.499 örnek) sınıf oranlarını koruyarak (`Stratified`) 5 eşit parçaya böler (`shuffle=True` ile önce karıştırır). Her seferinde 4 parça ile eğitip 1 parça ile test eder; bunu 5 kez tekrarlayıp ortalama ve standart sapma çıkarır.

3. **Eğitim, Zaman Ölçümü ve Metrik Hesaplama Döngüsü:**
   - `time.perf_counter()`: Yüksek hassasiyetli kronometre; `(son - ilk) * 1000` ile milisaniye (`ms`) hesaplar.
   - `model.fit(X_train, y_train)`: Modeli eğitim verisiyle eğitir.
   - `y_pred = model.predict(X_test)`: Test verisi için tahmin üretir.
   - `cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")`: Eğitim setinde 5-katlı CV doğruluk skorlarını döndürür.
   - `pos_label=1`: Precision, Recall ve F1 skorlarının **zehirli (`1`)** sınıfı baz alınarak hesaplanmasını garanti eder.
   - `cm = confusion_matrix(y_test, y_pred)`: 2x2 karmaşıklık matrisini üretir:
     - `cm[0, 0]`: TN (Gerçek Yenilebilir, Tahmin Yenilebilir)
     - `cm[0, 1]`: **FP (Yanlış Alarm)** — Yenilebilir mantara Zehirli dedi.
     - `cm[1, 0]`: **FN (Kaçırılan Zehirli)** — Zehirli mantara Yenilebilir dedi! *(En tehlikeli hata!)*
     - `cm[1, 1]`: TP (Gerçek Zehirli, Tahmin Zehirli)
   - `classification_report(..., digits=4)`: Her iki sınıf için Precision, Recall, F1 ve destek (support) sayılarını 4 ondalık hassasiyetle ekrana basar.

---

### Bölüm 5: Karmaşıklık Matrisleri (Kod Hücresi 6)

#### Bu hücre ne yapıyor?
4 modelin karmaşıklık matrislerini 2x2'lik bir ızgarada (heatmap) hem ham örnek sayısı hem de satır bazlı yüzde olarak görselleştirir.

#### Kodun Önemli Detayları
- `axes = axes.ravel()`: 2x2 boyutlu `axes` matrisini tek boyutlu 4 elemanlı listeye düzleştirir (`axes[0]..axes[3]`), böylece tek bir `for` döngüsüyle kolayca gezilir.
- **Satır Bazlı Yüzde Hesabı:**
  ```python
  row_totals = cm.sum(axis=1, keepdims=True)
  pct = cm[r, c] / row_totals[r, 0] * 100
  annot[r, c] = f"{cm[r, c]}\n(%{pct:.1f})"
  ```
  - Her satır gerçek sınıfı temsil eder (üst satır 842 Yenilebilir, alt satır 783 Zehirli). Satır toplamına bölerek örneğin "gerçekten zehirli olanların yüzde kaçını yakaladık (Recall)" bilgisini doğrudan kutucuğun içine yazar.
- `sns.heatmap(..., annot=annot, fmt="")`: Özel oluşturduğumuz metin etiketlerini (`842\n(%100.0)`) hücrelerin içine basar. `fmt=""` yazılmazsa Seaborn sayıları formatlamaya çalışıp hata verir.
- **Grafikten Çıkan Sonuç:**
  - **Karar Ağaçları, Rasgele Ormanlar ve KNN:** 842 Yenilebilir'in 842'sini, 783 Zehirli'nin 783'ünü doğru bildi (**0 FP, 0 FN**).
  - **Naive Bayes:** 842 Yenilebilir'in 835'ini doğru, **7'sini yanlış (FP=7)**; 783 Zehirli'nin 702'sini doğru, **81'ini yanlış (FN=81)** sınıflandırdı.

---

### Bölüm 6: Sonuç Tablosu ve Performans Karşılaştırması (Kod Hücresi 7 ve 8)

#### Kod Hücresi 7: Özet ve Genişletilmiş Tablolar
- `result_table`: Rapor şablonunda istenen 4 temel metriği (`Accuracy`, `F1-score`, `Precision`, `Recall`) 4 ondalık basamakla (`f"{v:.4f}"`) formatlayıp gösterir.
- `extended_table`: Ek olarak 5-Katlı CV ortalaması ve standart sapması, FN/FP sayıları ile eğitim/tahmin sürelerini (ms) gösterir.

**Elde Edilen Gerçek Sonuçlar:**

| Model | Accuracy | Precision | Recall | F1-score | 5-Katlı CV (Ort. ± Std.) | FN (Kaçırılan Zehirli) | FP | Eğitim (ms) | Tahmin (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Karar Ağaçları** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9997 ± 0.0006 | 0 | 0 | 13.6 | 0.4 |
| **Rasgele Ormanlar** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000 ± 0.0000** | **0** | **0** | 157.5 | 10.5 |
| **Naive Bayes** | 0.9458 | 0.9901 | 0.8966 | 0.9410 | 0.9494 ± 0.0109 | 81 | 7 | 3.4 | 0.7 |
| **K-en yakın komşu** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9994 ± 0.0012 | 0 | 0 | 0.8 | 175.1 |

> **Dikkat Çekici Detay (Süre Karşılaştırması):**
> KNN'in eğitim süresi sadece **0.8 ms** iken tahmin süresi **175.1 ms**'dir! Çünkü KNN **tembel öğrenen (lazy learner)** bir algoritmadır: eğitimde sadece veriyi hafızaya alır, asıl işi (1.625 test örneğinin 6.499 eğitim örneğine 116 boyutta mesafesini hesaplamak) tahmin anında yapar. Buna karşılık Karar Ağacı (0.4 ms) ve Rasgele Orman (10.5 ms) tahmin anında çok hızlıdır.

#### Kod Hücresi 8: Gruplanmış Çubuk Grafik
- `results_df[...].melt(id_vars="Model", var_name="Metrik", value_name="Skor")`: Geniş formatlı tabloyu Seaborn'un `hue="Metrik"` parametresiyle çizebilmesi için uzun (long) formata çevirir.
- `ax.set_ylim(0.85, 1.04)`: Modeller arasındaki farklar net görünsün diye Y eksenini 0.85'ten başlatır (0'dan başlasa %94.5 ile %100 arasındaki fark küçük görünürdü).
- `ax.bar_label(container, fmt="%.3f", ...)`: Her çubuğun üstüne skor değerini otomatik yazar.

---

### Bölüm 7: Derinlemesine Analiz (Kod Hücresi 9)

Bu hücre projeyi sıradan bir "model eğitip sonuç basma" çalışmasından çıkarıp **bilimsel olarak açıklayan** en güçlü bölümdür. 4 ayrı analiz yapar:

#### 1. Rasgele Ormanlar Öznitelik Önem Sıralaması (Toplulaştırılmış)
```python
rf_model = trained_models["Rasgele Ormanlar"]
ohe_imp = pd.Series(rf_model.feature_importances_, index=feature_names)

orig_imp = {}
for fn, val in ohe_imp.items():
    orig_col = fn.rsplit("_", 1)[0]
    orig_imp[orig_col] = orig_imp.get(orig_col, 0.0) + val
```
- **Buradaki akıllıca hamle ne?** One-Hot Encoding sonrası `odor` sütunu `odor_n`, `odor_f`, `odor_a` gibi 9 ayrı sütuna bölünmüştü. `rf_model.feature_importances_` bu 116 sütunun her birine ayrı ayrı önem puanı verir.
- `fn.rsplit("_", 1)[0]`: Sütun adını sondaki alt çizgiden (`_`) bir kez böler ve sol tarafı alır (örneğin `stalk-surface-below-ring_y` -> `stalk-surface-below-ring`).
- Aynı orijinal özelliğe ait alt sütunların önem puanlarını toplayarak **orijinal özellik bazında toplam Gini önemini** bulur ve en önemli 10 özelliği yatay çubuk grafikle (`figures/feature_importance.png`) çizer.
- **Yorum:** En belirleyici özellik açık ara `odor` (koku), ardından `spore-print-color` (spor izi rengi), `gill-size` (lamel boyutu) ve `gill-color` gibi özellikler gelir.

#### 2. Karar Ağacı Yapısı ve Kuralları
```python
dt_model = trained_models["Karar Ağaçları"]
print(f"Karar Ağacı Derinliği: {dt_model.get_depth()} | Yaprak Düğüm Sayısı: {dt_model.get_n_leaves()}\n")
print(export_text(dt_model, feature_names=list(feature_names), max_depth=3))
```
- **Çıktı:** Derinlik = **7**, Yaprak Düğüm Sayısı = **14**.
- **Neden önemli?** 6.499 satırlık ve 116 sütunluk bir veri setini sadece **14 yaprak düğümle** (çok sade ve kısa kurallarla) %100 ayırabilmesi, modelin veriyi **ezberlemediğini (overfitting yapmadığını)**, aksine veri setinde gerçekten net biyolojik karar kuralları bulunduğunu kanıtlar!
- **İlk Kural Nasıl Okunur?**
  - `odor_n <= 0.50`: Mantar **kokusuz değilse** (yani bir kokusu varsa, `odor_n == 0`) -> sol dala git.
  - `odor_n > 0.50`: Mantar **kokusuzsa** (`odor_n == 1`) -> sağ dala git, sonra `spore-print-color_r` (yeşil spor izi var mı?) kontrol et. Eğer varsa (`> 0.50`) direkt `class: 1` (Zehirli)!

#### 3. KNN `k`-Değeri Duyarlılık Analizi
```python
for k in [1, 3, 5, 7, 9, 11]:
    knn_k = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    acc_k = accuracy_score(y_test, knn_k.predict(X_test))
```
- `k=1, 3, 5, 7, 9` için Test Doğruluğu **1.0000 (%100)**.
- `k=11` olunca komşuluk alanı fazla genişlediği için doğruluk çok hafif düşer: **0.9988 (%99.88)**.
- **Yorum:** Seçtiğimiz `k=5` değeri hem kararlı hem de optimum bölgededir.

#### 4. Naive Bayes Varyant Kontrolü (`GaussianNB` vs `MultinomialNB`)
```python
gnb = GaussianNB().fit(X_train, y_train)
gnb_pred = gnb.predict(X_test)
```
- **Neden bu ek kontrol yapıldı?** "Acaba `MultinomialNB` yerine `GaussianNB` kullansaydık %100 olur muydu?" sorusuna önceden bilimsel yanıt vermek için!
- **Sonuç:** `GaussianNB` de **%96.18 Accuracy** (Precision: %92.87, Recall: %99.74, F1: %96.18) ile diğer üç modelin gerisinde kalmıştır. Bu da sorunun seçilen Naive Bayes varyantından değil, algoritmanın temelindeki **"öznitelikler birbirinden bağımsızdır"** varsayımından kaynaklandığını doğrular.

---

## 3. Sunumda Kullanabileceğin Temel Kavramlar Sözlüğü

- **Accuracy (Doğruluk):** Tüm tahminlerin yüzde kaçı doğru? Formül: `(TP + TN) / Toplam`
- **Precision (Kesinlik):** "Zehirli" dediğimiz mantarların gerçekten yüzde kaçı zehirli? Formül: `TP / (TP + FP)`
- **Recall (Duyarlılık):** Gerçekten zehirli olan mantarların yüzde kaçını yakalayabildik? Formül: `TP / (TP + FN)` — **Bu projede en kritik metrik!**
- **F1-Score:** Precision ve Recall'un harmonik ortalaması. İkisi arasındaki dengeyi gösterir.
- **False Negative (FN):** Zehirli mantara "Yenilebilir" demek (Naive Bayes'te 81 adet — hayati risk!).
- **False Positive (FP):** Yenilebilir mantara "Zehirli" demek (Yanlış alarm — sadece mantarı çöpe atarsın, hayati risk yok).
- **Gini Safsızlığı:** Karar ağacında bir düğümün ne kadar "karışık" olduğunu ölçer. Gini = 0 ise o düğümdeki tüm mantarlar tek sınıftır (saf düğüm).

---

## 4. Hocadan Gelebilecek Muhtemel Sorular ve Hazır Cevaplar (Q&A)

**Soru 1: Üç model birden %100 doğruluk vermiş. Overfitting (aşırı öğrenme) veya veri sızıntısı (data leakage) olabilir mi?**
> **Cevap:** *"Hayır hocam, bunu üç farklı yolla doğruladık. Birincisi, One-Hot Encoding işlemini `train_test_split` sonrası yalnızca eğitim setinde `fit` ederek veri sızıntısını tamamen engelledik. İkincisi, eğitim seti üzerinde 5-katlı tabakalı çapraz doğrulama yaptık ve Random Forest 5 katmanın tamamında `1.0000 ± 0.0000`, Decision Tree `0.9997`, KNN `0.9994` aldı. Üçüncüsü, Karar Ağacı yalnızca 7 derinlik ve 14 yaprak düğümle bu başarıya ulaştı; yani ezberleme değil, `odor` ve `spore-print-color` gibi özelliklerin doğadaki çok keskin ayırt ediciliği söz konusu."*

**Soru 2: `stalk-root` sütunundaki `?` değerlerini neden silmedin ya da en sık görülen değerle (mod) doldurmadın?**
> **Cevap:** *"`?` değerleri 2.480 satırla verinin %30.5'ini oluşturuyor. Bu satırları silseydik verimizin neredeyse üçte birini kaybedecektik. Mod ile doldursaydık da aslında bilinmeyen bir morfolojik durumu yapay olarak başka bir kategoriye atamış olacaktık. Bunun yerine `'missing'` adında ayrı bir kategori olarak tutarak hem veri kaybını önledik hem de eksikliğin kendi bilgi değerini koruduk."*

**Soru 3: Neden `LabelEncoder` değil de `OneHotEncoder` kullandın?**
> **Cevap:** *"Veri setimizdeki tüm özellikler renk, koku, şapka şekli gibi sırasız (nominal) kategorilerdir. `LabelEncoder` bunlara 0, 1, 2, 3 gibi sayılar atadığı için özellikle mesafe tabanlı KNN algoritması kategoriler arasında yapay bir büyüklük-küçüklük ilişkisi varmış gibi davranır. `OneHotEncoder` her kategoriyi bağımsız 0/1 sütununa dönüştürerek bu hatayı önler."*

**Soru 4: Naive Bayes neden %94.58'de kaldı ve 81 tane zehirli mantarı kaçırdı?**
> **Cevap:** *"Naive Bayes, tüm özniteliklerin sınıfa bağlı olarak birbirinden tamamen bağımsız olduğunu varsayar. Oysa mantarlarda koku, spor izi rengi, lamel boyutu ve sap yüzeyi gibi özellikler tek başlarına değil, birlikte kombinasyon oluşturduğunda anlam kazanır. Örneğin kokusuz (`odor=n`) bir mantarın zehirli olup olmadığı spor izi rengine bağlıdır. Ağaç tabanlı modeller ve KNN bu doğrusal olmayan özellik etkileşimlerini yakalayabilirken Naive Bayes yakalayamadığı için daha düşük performans gösterdi."*

**Soru 5: Üç model de test setinde %100 aldı. Gerçek hayatta bir uygulama yapsan hangisini seçersin?**
> **Cevap:** *"**Rasgele Ormanlar (Random Forest)** modelini seçerim. Çünkü 5-katlı çapraz doğrulamada sıfır standart sapmayla (`1.0000 ± 0.0000`) en kararlı model oldu. Tek bir karar ağacına göre 100 ağacın oylaması sayesinde yeni/gürültülü verilere karşı aşırı öğrenmeye daha dirençli; KNN'e göre ise tahmin aşamasında yaklaşık 17 kat daha hızlı (10.5 ms vs 175.1 ms)."*
