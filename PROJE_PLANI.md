# Evolutionary MCTS (Connect Four) — Adım Adım Proje Planı

> **Kaynak Rehber:** `AIMA_PROJECTS.docx` — Proje 05 (*Evolutionary Monte Carlo Tree Search*) ve *Shared Experimental Framework*  
> **Ekip:** 2 Grup Üyesi (Üye 1 & Üye 2)  
> **Programlama Dili:** Python 3  
> **Oyun Ortamı:** Connect Four (6×7)  
> **Ders / Rapor Dili:** Türkçe  

---

## 1. Proje Özeti, Araştırma Sorusu ve Hipotez

* **Temel Amaç:** Klasik Monte Carlo Tree Search (MCTS) algoritmasının **seçim (UCT keşif katsayısı $C$)** ve **simülasyon (rollout politikası)** bileşenlerini Genetik Algoritma (GA) ile evrimleştirerek, sınırlı hesaplama bütçesi altında standart MCTS ve el yapımı sezgisel MCTS'ye kıyasla karar kalitesini artırmak.
* **Araştırma Sorusu:** *Connect Four oyununda MCTS'nin UCT keşif katsayısı ve sezgisel rollout ağırlıklarının Genetik Algoritma ile birlikte evrimleştirilmesi, hem eşit simülasyon bütçesi hem de eşit gerçek zaman (wall-clock) bütçesi altında standart MCTS ve klasik kontrol yöntemlerine göre daha yüksek kazanma oranı sağlar mı?*
* **Ölçülebilir Hipotez:**
  1. Evrimleştirilmiş rollout politikası + $C$ katsayısı, **eşit simülasyon bütçesinde** standart MCTS, rastgele arama ve Grid Search ile ayarlanmış MCTS'ye göre istatistiksel olarak anlamlı biçimde daha yüksek kazanma oranı elde eder.
  2. Rollout özellikleri hafif (bitboard tabanlı) tutulduğunda, evrimsel MCTS'nin simülasyon başına ek işlem maliyeti dengelenir ve **eşit wall-clock zaman bütçesinde** de avantaj korunur (veya bu ödünleşim nicel olarak ölçülür).

---

## 2. Önerilen Proje Klasör Yapısı

```text
evolutionary-mcts-connect4/
├── README.md                     # Kurulum, çalıştırma ve tekrarlanabilirlik talimatları
├── requirements.txt              # numpy, scipy, matplotlib, pandas, pytest vb.
├── configs/
│   └── default.yaml              # Tüm hiperparametreler, bütçeler ve seed listeleri
├── env/
│   ├── connect_four.py           # Bitboard tabanlı hızlı 6×7 Connect Four motoru
│   ├── features.py               # Hızlı hamle/durum özellik çıkarıcı
│   └── openings.py               # Eğitim (train) ve test (held-out) açılış pozisyonları
├── mcts/
│   ├── node.py                   # MCTS düğüm yapısı (ziyaret, toplam ödül, çocuk düğümler)
│   ├── rollout_policies.py       # Rastgele, el yapımı ve parametrik/evrimsel rollout
│   └── mcts.py                   # Simülasyon ve wall-clock bütçeli MCTS çekirdeği
├── agents/
│   ├── base.py                   # Ortak Agent arayüzü
│   ├── random_agent.py           # Rastgele referans rakip
│   ├── alphabeta_agent.py        # Sabit derinlikli Alpha-Beta referans rakip
│   └── mcts_agent.py             # Baseline, Handcrafted, Grid-C, Evolutionary MCTS sarmalayıcıları
├── evolution/
│   ├── chromosome.py             # Kromozom tanımı, sınırlar ve ablasyon maskeleri
│   ├── operators.py              # Turnuva seçilimi, SBX/aritmetik çaprazlama, Gauss mutasyonu
│   ├── fitness.py                # Paralel fitness değerlendirme (eğitim seti)
│   └── ga.py                     # Ana GA döngüsü, elitizm, checkpoint ve loglama
├── experiments/
│   ├── run_grid_search.py        # C katsayısı grid search + rastgele ağırlık arama kontrolü
│   ├── run_evolution.py          # 10 bağımsız seed ile GA eğitim koşumları
│   ├── run_ablation.py           # GA-C, GA-Rollout, GA-Full ablasyon deneyleri
│   └── run_benchmark.py          # Held-out test: eşit simülasyon & eşit wall-clock turnuvaları
├── analysis/
│   ├── stats.py                  # Ortalama, std, %95 güven aralığı, anlamlılık testleri
│   └── plots.py                  # Yakınsama, bütçe-kazanma ve ablasyon grafikleri
├── tests/
│   ├── test_connect_four.py      # Oyun kuralları ve bitboard doğruluk testleri
│   ├── test_mcts.py              # UCT, rakip perspektifi ve taktik hamle testleri
│   └── test_ga.py                # Kromozom sınırları, operatörler ve seed tekrarlanabilirliği
├── results/                      # Ham JSON/CSV deney çıktıları, en iyi kromozomlar, grafikler
└── report/                       # Türkçe makale formatında rapor (LaTeX/Markdown/Word)
```

---

## 3. Adım Adım Uygulama Planı

### Aşama 0 — Hazırlık, Literatür Taraması ve Ortak Arayüz (Ortak)

- [ ] **0.1. Literatür Taraması (5–10 Makale):**
  - *Üye 1 (3–5 makale):* Klasik MCTS & UCT (Kocsis & Szepesvári 2006, Browne et al. 2012 *A Survey of MCTS Methods*), Connect Four / oyun ağaçlarında MCTS ve sezgisel rollout uygulamaları.
  - *Üye 2 (3–5 makale):* Evolutionary MCTS, GP/GA ile UCT formülü veya rollout politikası evrimi (ör. Benbassat & Sipper, Lucas et al., Baier & Winands, Perez et al.).
  - Her makale için kısa not çıkarılır: *yöntem, oyun, neyi evrimleştirmiş, temel bulgu, bizim çalışmamızla farkı*.
- [ ] **0.2. Ders Hocasıyla Kapsam Onayı:**
  - Seçilen oyun (Connect Four), kromozom yapısı ($C$ + 5 rollout ağırlığı + $\tau$), ablasyon planı ve 10-seed deney bütçesi hocayla teyit edilir.
  - Rapor dilinin Türkçe (veya istenen şablon/formatın) netleştirilmesi.
- [x] **0.3. Repo ve Ortam Kurulumu:**
  - Git deposu açılır, `main` + özellik dalları (`feat/env-mcts`, `feat/ga-exp`) belirlenir.
  - Python sanal ortamı (`venv`) ve `requirements.txt` hazırlanır.
- [x] **0.4. Ortak Arayüz (API) Sözleşmesinin Dondurulması:**
  - İki üyenin birbirini beklemeden paralel çalışabilmesi için aşağıdaki sınıfların imzaları baştan sabitlenir:
    - `ConnectFourState`: `legal_moves()`, `apply_move(col)`, `clone()`, `is_terminal()`, `winner()`, `current_player`
    - `Agent`: `select_move(state, sim_budget=None, time_budget_ms=None, rng=None) -> int`
    - `Chromosome`: `[C, w_win, w_block, w_three, w_two, w_center, tau]`

---

### Aşama 1 — Connect Four Motoru ve Özellik Çıkarıcı (Üye 1)

- [ ] **1.1. Hızlı Bitboard Connect Four Motoru (`env/connect_four.py`):**
  - 6×7 tahta için 2 adet 64-bit tam sayı (`player_mask`, `total_mask`) kullanan bitboard implementasyonu yazılır (Python'da 2D listeye göre ~5–15× daha hızlıdır).
  - Yatay, dikey ve iki çapraz 4'lü kazanma kontrolü sabit zamanlı $O(1)$ bit kaydırma işlemleriyle yapılır.
  - Tahtayı terminalde okunabilir basan yardımcı metot (`render()`) eklenir.
- [ ] **1.2. Birim Testler (`tests/test_connect_four.py`):**
  - Yatay, dikey, pozitif/negatif çapraz galibiyetler, tam dolu tahtada beraberlik, dolu sütuna hamle hatası, kopyalama izolasyonu test edilir.
- [ ] **1.3. Hafif Özellik Çıkarıcı (`env/features.py`):**
  - Bir durum ve aday sütun için hızlıca şu 5 özellik hesaplanır:
    1. `f_win`: Hamle anında 4'lü tamamlayıp kazandırıyor mu? (`0/1`)
    2. `f_block`: Hamle rakibin bir sonraki turda anında kazanmasını engelliyor mu? (`0/1`)
    3. `f_three`: Hamle oyuncuya yeni açık 3'lü tehdit oluşturuyor mu?
    4. `f_two`: Hamle oyuncuya yeni açık 2'li oluşum kazandırıyor mu?
    5. `f_center`: Sütunun merkeze yakınlık skoru (sütun 3 en yüksek, 0 ve 6 en düşük).
  - Özellik hesaplama hızı mikro-benchmark ile ölçülür (rollout performansını boğmamalı).
- [ ] **1.4. Eğitim ve Test Açılış Pozisyonları (`env/openings.py`):**
  - Connect Four deterministik olduğu için hep boş tahtadan başlamak çeşitliliği azaltır.
  - Sabit bir seed ile geçerli, bitmemiş (*non-terminal*) 2–4 hamlelik açılış pozisyonları üretilir ve kesin olarak ikiye ayrılır:
    - **Train Openings** (ör. 20 pozisyon — yalnızca GA eğitimi ve Grid Search için)
    - **Held-Out Test Openings** (ör. 40 pozisyon — yalnızca nihai kıyaslama için)

---

### Aşama 2 — Klasik MCTS ve Kontrol Ajanları (Üye 1)

- [ ] **2.1. Klasik MCTS Çekirdeği (`mcts/node.py`, `mcts/mcts.py`):**
  - **Selection:** Ziyaret edilmemiş çocuk düğüm varsa öncelikli seçilir; tüm çocuklar ziyaret edildiyse şu UCT formülü uygulanır:
    $$\text{UCT}_i = \frac{W_i}{N_i} + C \sqrt{\frac{\ln N_p}{N_i}}$$
  - **Expansion:** Terminal olmayan yaprakta yasal bir çocuk düğüm eklenir.
  - **Simulation:** Dışarıdan enjekte edilen `rollout_policy` ile oyun sonuna kadar simülasyon yapılır.
  - **Backpropagation:** Her düğüm kendi hamlesini yapan oyuncunun bakış açısına göre güncellenir (*kazanma = +1.0, beraberlik = 0.5, kayıp = 0.0*).
  - **Çift Bütçe Desteği:**
    - `sim_budget`: Tam olarak $K$ simülasyon çalıştırır.
    - `time_budget_ms`: `time.perf_counter()` ile $T$ milisaniye dolana kadar simülasyon çalıştırır ve yapılan simülasyon sayısını da kaydeder.
  - **Son Hamle Seçimi:** Kök düğümde en çok ziyaret edilen çocuk (*robust child*) seçilir.
- [ ] **2.2. Rollout Politikaları (`mcts/rollout_policies.py`):**
  - `RandomRolloutPolicy`: Geçerli hamlelerden tekdüze rastgele seçim.
  - `WeightedRolloutPolicy(weights, tau)`: Her yasal hamleye $s(a) = \sum_k w_k f_k(s, a)$ skoru verir; `tau` parametresi ile softmax olasılık dağılımından (veya $\epsilon$-greedy) hamle seçer.
  - `HandcraftedRolloutPolicy`: Alan bilgisine dayalı sabit, makul elle seçilmiş ağırlıklar (ör. `w_win=10, w_block=8, w_three=2, w_two=0.5, w_center=0.5`).
- [ ] **2.3. Kontrol ve Referans Ajanlar (`agents/`):**
  - **Baseline:** Standart MCTS ($C = \sqrt{2}$, rastgele rollout).
  - **Handcrafted MCTS:** Standart $C = \sqrt{2}$ + el yapımı sezgisel rollout.
  - **Referans Rakipler (Karar Kalitesi / Held-Out Değerlendirme İçin):**
    - `RandomAgent` (temel doğrulama)
    - `AlphaBetaAgent(depth=4)` (sabit, deterministik taktik rakip — MCTS'nin karar kalitesini dışsal bir ölçütle test etmek için)
    - Yüksek bütçeli standart MCTS (ör. 2000 simülasyonlu referans MCTS).
- [ ] **2.4. MCTS Doğruluk Testleri (`tests/test_mcts.py`):**
  - 1 hamlede kazanma pozisyonunda MCTS'nin kazanan sütunu seçmesi,
  - Rakibin 1 hamlede kazanma tehdidini bloklaması,
  - Aynı `seed` verildiğinde birebir aynı hamleyi üretmesi,
  - Basit rastgele rakibe karşı standart MCTS'nin %95+ kazanma oranına ulaşması doğrulanır.

---

### Aşama 3 — Evrimsel Algoritma (GA) ve Paralel Eğitim (Üye 2)

- [ ] **3.1. Kromozom Tasarımı ve Ablasyon Modları (`evolution/chromosome.py`):**
  - Tam kromozom: `[C, w_win, w_block, w_three, w_two, w_center, tau]`
  - Makul arama aralıkları tanımlanır (ör. $C \in [0.1, 3.0]$, $w_i \in [0.0, 10.0]$, $\tau \in [0.1, 5.0]$).
  - Üç ablasyon modu aynı kod tabanında desteklenir:
    1. **`GA-C`:** Yalnızca $C$ evrimleşir (rollout rastgele kalır).
    2. **`GA-Rollout`:** $C = \sqrt{2}$ sabit kalır, yalnızca rollout ağırlıkları ve $\tau$ evrimleşir.
    3. **`GA-Full`:** $C$ + rollout ağırlıkları + $\tau$ birlikte evrimleşir.
- [ ] **3.2. Genetik Operatörler (`evolution/operators.py`):**
  - **Seçilim:** Turnuva seçilimi (ör. $k = 3$).
  - **Çaprazlama:** Aritmetik veya SBX çaprazlama (ör. $p_c = 0.8$).
  - **Mutasyon:** Her gene belirli olasılıkla ($p_m = 0.2$) Gauss gürültüsü eklenmesi ve aralığa kırpılması (*clamping*).
  - **Elitizm:** Her nesilde en iyi 1–2 birey doğrudan bir sonraki nesle aktarılır.
- [ ] **3.3. Gürültüye Dayanıklı Fitness Fonksiyonu (`evolution/fitness.py`):**
  - Her aday birey, **eğitim açılış pozisyonları** üzerinden eğitim rakibine (ör. standart MCTS + hafif çeşitlilik için düşük derinlikli Alpha-Beta) karşı **hem 1. oyuncu hem 2. oyuncu** olarak eşleşir.
  - **Common Random Numbers (CRN) tekniği:** Aynı nesildeki tüm bireyler aynı açılış alt kümesi ve eşleştirilmiş seed'lerle değerlendirilerek fitness gürültüsü azaltılır.
  - Fitness skoru: Ortalama maç puanı ($\text{Galibiyet}=1,\; \text{Beraberlik}=0.5,\; \text{Mağlubiyet}=0$).
- [ ] **3.4. Paralel GA Motoru (`evolution/ga.py`):**
  - `concurrent.futures.ProcessPoolExecutor` ile popülasyondaki bireyler tüm CPU çekirdeklerinde paralel değerlendirilir.
  - Her nesilde: `generation`, `best_fitness`, `mean_fitness`, `std_fitness`, `best_chromosome`, `elapsed_time_sec` değerleri JSON/CSV olarak diske yazılır (elektrik kesintisi/iptal durumunda kaldığı yerden devam edebilmek için checkpoint).
- [ ] **3.5. Küçük Ölçekli Uçtan Uca Pilot Koşum:**
  - Küçük popülasyon (ör. 10 birey, 5 nesil, 50 simülasyon) ile tüm boru hattının hatasız çalıştığı ve eğitim süresinin ne kadar sürdüğü ölçülür; buna göre tam deney bütçesi kesinleştirilir.

---

### Aşama 4 — Kontroller, Ablasyon ve Nihai Deneyler (Üye 2 + Üye 1 Destek)

- [ ] **4.1. Kontrol Deneyleri (`experiments/run_grid_search.py`):**
  - **Grid Search ($C$):** Örneğin $C \in \{0.2, 0.5, 0.8, 1.0, 1.2, \sqrt{2}, 1.8, 2.2, 2.8\}$ değerleri eğitim setinde taranır, en iyi $C^*$ seçilir.
  - **Random Weight Search:** GA ile **eşit toplam değerlendirme bütçesi** (aynı sayıda aday değerlendirme) verilerek rastgele üretilen kromozomlardan en iyisi seçilir. *(Evrimin rastgele aramadan gerçekten üstün olduğunu kanıtlamak için.)*
- [ ] **4.2. Ana Evrim Koşumları — 10 Bağımsız Seed (`experiments/run_evolution.py`, `run_ablation.py`):**
  - 10 sabit ve kayıtlı seed (ör. `seeds = [101, 202, ..., 1010]`) ile:
    - `GA-C` (10 koşum)
    - `GA-Rollout` (10 koşum)
    - `GA-Full` (10 koşum)
  - Her koşumun **toplam eğitim süresi (training cost)** ayrı kaydedilir.
- [ ] **4.3. Held-Out Test Turnuvaları (`experiments/run_benchmark.py`):**
  - Eğitimde hiç görülmemiş **held-out açılış pozisyonları** ve rakipler üzerinde tüm yöntemler (10 bağımsız koşumun en iyi modelleri dahil) değerlendirilir:
    1. `Baseline MCTS` (rastgele rollout, $C=\sqrt{2}$)
    2. `Grid-C MCTS`
    3. `Random-Search MCTS`
    4. `Handcrafted MCTS`
    5. `GA-C MCTS`
    6. `GA-Rollout MCTS`
    7. `GA-Full MCTS`
  - **Deney 1 — Eşit Simülasyon Bütçesi:** Hamle başına `100, 250, 500, 1000` simülasyon.
  - **Deney 2 — Eşit Wall-Clock Zaman Bütçesi:** Hamle başına `25 ms, 50 ms, 100 ms, 250 ms`.
  - **Deney 3 — Hedef Performans Maliyeti:** Örneğin Baseline MCTS'ye (250 simülasyon) veya Alpha-Beta(derinlik=4)'e karşı %70 kazanma oranına ulaşmak için gereken simülasyon sayısı ölçülür.
  - Her maçta hamle başına ortalama **çıkarım süresi (inference time)** ve saniyedeki simülasyon sayısı kaydedilir.

---

### Aşama 5 — İstatistiksel Analiz ve Görselleştirme (Üye 2)

- [ ] **5.1. İstatistiksel Özetler (`analysis/stats.py`):**
  - Her yöntem ve her bütçe seviyesi için 10 koşum üzerinden:
    - **Ortalama (Mean)**
    - **Standart Sapma (Std)**
    - **%95 Güven Aralığı (95% CI)**
    - Baseline ve Handcrafted yöntemlere karşı istatistiksel anlamlılık testi (**Wilcoxon işaretli sıralar testi** veya eşleştirilmiş t-testi, $p$-değeri).
  - Evrimleşen ağırlıkların 10 koşum boyunca ortalaması ve standart sapması (hangi Connect Four özelliğinin tutarlı biçimde yüksek ağırlık aldığı analiz edilir).
- [ ] **5.2. Makale Kalitesinde Grafikler (`analysis/plots.py`):**
  1. **Evrim Yakınsama Grafiği:** Nesil vs. En İyi & Ortalama Fitness (10 koşum ortalaması + %95 CI gölge bandı).
  2. **Eşit Simülasyon Bütçesi Grafiği:** Simülasyon sayısı (100–1000) vs. Kazanma Oranı (tüm yöntemler, hata çubuklu).
  3. **Eşit Wall-Clock Zaman Grafiği:** Süre (25–250 ms) vs. Kazanma Oranı (tüm yöntemler, hata çubuklu).
  4. **Ablasyon Karşılaştırma Grafiği/Tablosu:** `Baseline` → `Grid-C` → `GA-C` → `GA-Rollout` → `GA-Full` → `Handcrafted`.
  5. **Maliyet Tablosu:** Yöntemlere göre *Eğitim Süresi* vs. *Hamle Başına Çıkarım Süresi* ve *Simülasyon/Saniye*.

---

### Aşama 6 — Makale Formatında Türkçe Rapor ve Teslimat (Ortak)

Raporun akademik makale yapısında (6–10 sayfa arası, öz ve yoğun) hazırlanması önerilir:

- [ ] **1. Özet (Abstract)** *(Ortak)* — Problem, yöntem, ana sayısal bulgular.
- [ ] **2. Giriş** *(Üye 1)* — MCTS'nin önemi, sınırlı bütçede seçim/rollout problemi, araştırma sorusu ve hipotez.
- [ ] **3. İlgili Çalışmalar (Literatür Taraması)** *(Ortak — 5–10 makale)* — Klasik MCTS, sezgisel rollout, Evolutionary MCTS çalışmaları ve konumlandırma.
- [ ] **4. Yöntem**
  - *4.1. Connect Four Ortamı ve Özellik Tasarımı* *(Üye 1)*
  - *4.2. Klasik MCTS ve Kontrol Yöntemleri* *(Üye 1)*
  - *4.3. Evrimsel MCTS (Kromozom, Operatörler, Fitness ve Ablasyon Tasarımı)* *(Üye 2)*
- [ ] **5. Deneysel Kurulum** *(Üye 2)* — Donanım bilgisi, tüm hiperparametreler, seed listesi, train/held-out ayrımı, çift bütçe protokolü.
- [ ] **6. Deneysel Bulgular ve Analiz** *(Üye 2)* — Eşit simülasyon sonuçları, eşit wall-clock sonuçları, ablasyon sonuçları, evrimleşmiş ağırlıkların yorumu, eğitim/çıkarım maliyet analizi.
- [ ] **7. Tartışma ve Sınırlılıklar** *(Ortak)* — Sezgisel rollout'un hız-kalite ödünleşimi, Python performans etkisi, aşırı öğrenme (overfitting) riski, gelecek çalışmalar (ör. GP ile UCT formülü evrimi).
- [ ] **8. Sonuç** *(Ortak)* — Hipotezlerin değerlendirilmesi.
- [ ] **9. Kaynakça** *(Ortak)* — AIMA 4. baskı + incelenen 5–10 makale.

---

## 4. Özet Sorumluluk Matrisi

| Alan | Üye 1 | Üye 2 |
| :--- | :---: | :---: |
| Literatür taraması (toplam 5–10 makale) | 3–5 makale | 3–5 makale |
| Ortak API tasarımı ve hocadan onay | Birlikte | Birlikte |
| Bitboard Connect Four + özellik çıkarıcı + açılış seti | **Sorumlu** | İnceleme |
| Klasik MCTS + Handcrafted + Referans Rakipler | **Sorumlu** | İnceleme |
| Genetik Algoritma + Paralel Fitness + Checkpoint | İnceleme | **Sorumlu** |
| Grid Search, Ablasyon ve 10-Seed Benchmark Koşumları | Destek | **Sorumlu** |
| İstatistiksel analiz (Mean, Std, %95 CI) ve grafikler | İnceleme | **Sorumlu** |
| Rapor yazımı (Giriş, MCTS, Ortam / Yöntem, Deney, Bulgular) | İlk yarı | İkinci yarı |
| Kod temizliği, `README.md` ve tekrarlanabilirlik kontrolü | Birlikte | Birlikte |

---

## 5. Kritik Riskler ve Önlemler

| Risk | Neden Önemli? | Önlem |
| :--- | :--- | :--- |
| **Python hız darboğazı** | GA + MCTS milyonlarca rollout gerektirir; yavaş tahta kodu deneyleri günlere uzatır. | 64-bit bitboard Connect Four + `ProcessPoolExecutor` paralelleştirme + hafif rollout özellikleri. |
| **Wall-clock testinde geriye düşme** | Akıllı rollout simülasyon başına daha yavaş çalışırsa aynı sürede daha az simülasyon yapar. | Özellikleri bit işlemleriyle $O(1)$'e yakın tut; gerekirse rollout içinde yalnızca ilk $k$ adımda sezgisel, sonra rastgele (veya erken durdurma) test et. |
| **Gürültülü fitness** | MCTS stokastik olduğu için az maçla değerlendirilen şanslı bireyler yanlış seçilebilir. | Common Random Numbers (CRN), 1. ve 2. oyuncu simetrik eşleşme ve yeterli eğitim maç sayısı (en az 10–20 maç/birey). |
| **Aşırı öğrenme (Overfitting)** | Birey tek bir rakibe veya tek açılışa ezber yapabilir. | Train ve held-out açılış pozisyonlarını kesin ayır; testte farklı bütçe ve rakiplerle (ör. Alpha-Beta) genellemeyi ölç. |
| **Tekrarlanabilirlik kaybı** | Seed kaydı unutulursa raporlanan sonuçlar yeniden üretilemez. | Tüm rastgelelikler `numpy.random.Generator(seed)` / `random.Random(seed)` üzerinden geçirilir, seed'ler `configs/default.yaml` ve sonuç JSON'larına yazılır. |

---

## 6. Final Teslimat Kontrol Listesi

- [ ] Tüm birim testler (`pytest`) sorunsuz geçiyor.
- [ ] `README.md` içinde tek komutla örnek deneylerin nasıl yeniden çalıştırılacağı yazılı.
- [ ] 10 bağımsız seed'in ham sonuçları (`results/`) ve yapılandırma dosyası (`configs/default.yaml`) teslim paketinde mevcut.
- [ ] Hem **eşit simülasyon** hem **eşit wall-clock** karşılaştırmaları tamamlandı.
- [ ] **Ablasyon** çalışması (`GA-C` vs `GA-Rollout` vs `GA-Full`) ve **Grid/Random Search** kontrolleri raporda yer alıyor.
- [ ] Eğitim maliyeti ile çıkarım maliyeti ayrı raporlandı; tüm temel metriklerde **ortalama, std ve %95 CI** verildi.
- [ ] Türkçe makale formatında rapor son okumadan geçirilip PDF olarak dışa aktarıldı.
