# Evolutionary MCTS — Connect Four (AIMA Proje 05)

Yapay Zeka ve Uzman Sistemler dersi kapsamında, Russell & Norvig'in *Artificial Intelligence: A Modern Approach (AIMA)* kitabındaki klasik **Monte Carlo Tree Search (MCTS)** algoritmasının **Genetik Algoritma (GA)** ile geliştirilmesini inceleyen 2 kişilik araştırma projesidir.

Detaylı adım adım yol haritası için: [`PROJE_PLANI.md`](PROJE_PLANI.md)

---

## Proje Kapsamı (Özet)

- **Oyun:** Connect Four (6×7)
- **Evrimleştirilen Bileşenler:** UCT keşif katsayısı ($C$) ve sezgisel rollout politika ağırlıkları (`w_win`, `w_block`, `w_three`, `w_two`, `w_center`, `tau`)
- **Kontroller & Ablasyon:** Standart MCTS (Baseline), Grid Search ($C$), Random Search, El Yapımı (Handcrafted) MCTS, `GA-C`, `GA-Rollout`, `GA-Full`
- **Değerlendirme:** 10 bağımsız seed, held-out açılış pozisyonları, **eşit simülasyon** ve **eşit wall-clock zaman** bütçeleri, ortalama / standart sapma / %95 güven aralığı.

---

## Ortak Arayüzler (Aşama 0 Sözleşmeleri)

İki grup üyesinin paralel çalışabilmesi için aşağıdaki ortak sözleşmeler sabitlenmiştir:

| Modül | Sözleşme / Sınıf | Sorumluluk |
| :--- | :--- | :--- |
| `env/base.py` | `GameState`, `MoveFeatures`, `FeatureExtractor` | Oyun durumu ve 5 temel Connect Four hamle özelliği |
| `env/connect_four.py` | `ConnectFourState`, `has_won_bitboard` | 64-bit bitboard tabanlı hızlı 6×7 Connect Four motoru (Aşama 1) |
| `env/features.py` | `ConnectFourFeatureExtractor` | Önceden hesaplanmış 69 pencereyle $O(1)$'e yakın 5'li özellik çıkarıcı (Aşama 1) |
| `env/openings.py` | `Opening`, `generate_openings` | Ayrık eğitim (train) ve held-out test açılış pozisyonları üreticisi (Aşama 1) |
| `mcts/base.py` | `SearchBudget`, `SearchStats`, `RolloutPolicy` | Çift bütçe (simülasyon / wall-clock), arama istatistikleri ve tak-çıkar rollout |
| `agents/base.py` | `Agent` | Tüm ajanların (`Baseline`, `Handcrafted`, `GA`, `AlphaBeta`, `Random`) ortak imzası |
| `evolution/chromosome.py` | `Chromosome`, `AblationMode`, `GENE_BOUNDS` | Kromozom vektörü `[c, w_win, w_block, w_three, w_two, w_center, tau]` ve ablasyon kuralları |
| `experiments/match.py` | `MatchResult`, `play_match` | Tekrarlanabilir, seed kontrollü maç yürütücü ve süre/simülasyon kaydı |

### Ekip İş Bölümü ve Git Dalları (Sıradaki Modeller)

- **Üye 1 (`feat/mcts-agents`):** `mcts/` (Klasik MCTS + Rollout Politikaları) ve `agents/` (Baseline, Handcrafted, Random, Alpha-Beta)
- **Üye 2 (`feat/ga-experiments`):** `evolution/` (GA operatörleri, paralel fitness, checkpoint), `experiments/` ve `analysis/`

---

## Kurulum ve Testler

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ortak arayüz testlerini çalıştırmak için (ek paket kurmadan standart kütüphane ile de çalışır):

```bash
python3 -m unittest discover -s tests -v
# veya pytest kuruluysa:
pytest
```
