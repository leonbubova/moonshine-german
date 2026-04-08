# Custom Moonshine Training — Research-Dokument

> **Erstellt:** 2026-03-02 | **Projekt:** Hush (On-Device Dictation for Android)
> **Zweck:** Entscheidungsgrundlage fuer deutsches Moonshine Fine-Tuning + Paper-Outline

---

## 1. Status Quo — Moonshine in Hush

Hush nutzt das Moonshine SDK fuer On-Device-Streaming-Transkription:

| Parameter | Wert |
|-----------|------|
| SDK | `ai.moonshine:moonshine-voice:0.0.48` |
| Modell | `tiny-streaming-en` (v2 Streaming) |
| Parameter | 33.6M |
| Groesse | ~26 MB (7 Komponenten) |
| Format | ONNX Runtime `.ort` |
| Audio | 16 kHz mono PCM Float, 100ms Buffer (1600 Samples) |

**7 Modell-Komponenten** (einzeln heruntergeladen nach `models/moonshine/tiny-streaming-en/`):
- `encoder.ort`, `decoder_kv.ort`, `cross_kv.ort`, `adapter.ort`, `frontend.ort`
- `streaming_config.json`, `tokenizer.bin`

**Streaming-Pipeline:** `DictationService.startStreaming()` → `MoonshineProvider.initialize(modelPath)` → `Transcriber.loadFromFiles(path, MOONSHINE_MODEL_ARCH_TINY_STREAMING)` → `addAudio(FloatArray)` → Callbacks (`onLineTextChanged`, `onLineCompleted`).

**ELF-Alignment Workaround:** Das Moonshine SDK liefert `.so`-Dateien mit 4KB `p_align` — Android 15+ erfordert 16KB. Hush patcht die ELF-Header via `scripts/fix_elf_alignment.py` im Build-Prozess.

**Problem:** Es gibt kein deutsches Moonshine-Modell. Das englische Modell gibt bei deutscher Sprache Unsinn aus.

---

## 2. Moonshine-Architektur

### v1 — Batch (Original Moonshine, Oktober 2024)

Encoder-Decoder mit Full-Attention Encoder. Kernunterschiede zu Whisper:

| Feature | Moonshine v1 | Whisper |
|---------|-------------|---------|
| Position Embeddings | RoPE | Absolute sinusoidal |
| Audio-Input | Raw Waveform (learned conv features) | Mel-Spektrogramm |
| Input-Kompression | 384x (3 Conv-Layers, Strides 64/3/2) | 320x |
| Sequenzlaenge | Variabel | Fix 30 Sekunden |
| Decoder FFN | SwiGLU | GELU |
| Encoder-Layers (Tiny) | 6 | 4 |
| Decoder-Layers (Tiny) | 6 | 4 |

**Modellgroessen (v1 Batch):**
- **Tiny:** 27.1M Parameter, ~26 MB
- **Base:** 61.5M Parameter, ~58 MB

**Tokenizer:** Byte-level BPE, uebernommen von Llama 1/2. Vokabular: 32,000 Basis-Tokens + 768 Special Tokens = 32,768 total.

> Quelle: [Moonshine Paper (arXiv:2410.15608)](https://arxiv.org/html/2410.15608v1)

### v2 — Streaming (Februar 2026)

Wesentliche Architektur-Aenderungen gegenueber v1:

- **Sliding-Window Self-Attention** im Encoder (keine absoluten/relativen Position Embeddings — "ergodischer" Encoder)
- **Context Adapter** zwischen Encoder und Decoder: addiert gelernte Positional Embeddings, alignt Dimensionen
- **Window Sizes:** (16,4) fuer erste/letzte zwei Layers, (16,0) fuer mittlere — ergibt 80ms Lookahead
- **Inkrementelle Verarbeitung:** Cachet Input-Encoding und Teil des Decoder-State

**v2 Streaming Modellgroessen:**

| Variante | Groesse | WER (LibriSpeech test-clean) |
|----------|---------|------------------------------|
| Tiny | 34 MB | 12.00% |
| Small | 123 MB | 7.84% |
| Medium | 245 MB | 6.65% |

> Quelle: [Moonshine v2 Paper (arXiv:2602.12241)](https://arxiv.org/html/2602.12241v1)

### Tokenizer und Deutsch

Der Llama-BPE-Tokenizer wurde primaer auf englischen Daten trainiert. Implikationen fuer Deutsch:

- **Funktioniert grundsaetzlich** — Byte-Level BPE kann beliebige Unicode-Zeichen repraesentieren
- **Geringere Token-Effizienz** — Deutsche Umlaute (ae, oe, ue, ss) und Komposita brauchen mehr Tokens pro Wort
- **Praezedenz:** Die "Flavors of Moonshine"-Modelle (Arabisch, Chinesisch, Koreanisch, Ukrainisch, Vietnamesisch) nutzen denselben Tokenizer — Moonshine AI haelt ihn offenbar fuer multilingual tauglich
- **Risiko:** Bei sehr langen deutschen Komposita koennte die Sequenzlaenge zum Bottleneck werden

---

## 3. Fine-Tuning-Optionen

### Option A: HuggingFace Transformers (nativ)

`MoonshineForConditionalGeneration` ist seit **Transformers v4.48.0** (Januar 2025) verfuegbar. Standard PyTorch `nn.Module` mit `labels`-Parameter in `forward()` — kompatibel mit HF Trainer, LoRA via PEFT, etc.

**Pro:** Natives HF-Oekosystem, volle Kontrolle, gut dokumentiert
**Con:** Nur fuer v1 Batch-Modelle out-of-the-box getestet

`MoonshineStreamingForConditionalGeneration` wurde am 3. Februar 2026 hinzugefuegt. Hat ebenfalls `labels`-Parameter, aber:
- Benoetigt Flash-Attention Backend fuer Sliding-Window
- Kein Community-Toolkit dafuer vorhanden
- Niemand hat oeffentlich dokumentiert, ein Streaming-Modell erfolgreich fine-getuned zu haben

> Quelle: [HuggingFace Moonshine Docs](https://huggingface.co/docs/transformers/en/model_doc/moonshine)

### Option B: Community Toolkit (pierre-cheneau)

**Repo:** [pierre-cheneau/finetune-moonshine-asr](https://github.com/pierre-cheneau/finetune-moonshine-asr)

Komplettes Training-Pipeline fuer Moonshine Tiny (27M):
- **Curriculum Learning** mit Schedule-Free Optimization
- Intelligente Audio-Segmentierung via Forced Alignment
- HuggingFace Dataset Integration
- Inference-Modi: Single-File, Batch, Live
- **ONNX-Export** fuer 10-30% schnellere Inference
- Voice Activity Detection
- TensorBoard Monitoring

**Referenz-Ergebnis:** Franzoesisches Modell (`moonshine-tiny-fr`) mit **21.8% WER** auf Test-Set, trainiert auf MLS Franzoesisch. **9x schneller als Echtzeit** auf CPU.

**Pro:** Erprobt, komplett, ONNX-Export inklusive
**Con:** Nur v1 Batch, muesste fuer v2 Streaming angepasst werden

### Option C: Moonshine AI Kommerzieller Service

Moonshine AI bietet "full retraining using their internal dataset" als kommerziellen Service an. Kein oeffentliches Pricing — Kontaktaufnahme ueber [moonshine.ai](https://www.moonshine.ai/) erforderlich.

**Pro:** Wahrscheinlich auch Streaming-Modelle moeglich, professioneller Support
**Con:** Keine Kostentransparenz, Abhaengigkeit von Drittanbieter, kein eigenes Know-how

---

## 4. Streaming vs Batch — Das Kernproblem

### Situation

Hush nutzt v2 Streaming (`tiny-streaming-en`). Fine-Tuning ist aktuell nur fuer v1 Batch erprobt. Das ist das zentrale technische Risiko.

### Optionen

**Option 1: v1 Batch fine-tunen, Streaming ignorieren**
- Hush-Integration muesste auf Batch-Modus umgestellt werden (Aufnahme → Transkription statt Live-Streaming)
- User Experience verschlechtert sich signifikant (kein Live-Text mehr)
- Am einfachsten umzusetzen

**Option 2: v1 Batch fine-tunen, danach v2 Streaming testen**
- `MoonshineStreamingForConditionalGeneration` existiert in HF Transformers
- Theoretisch koennten fine-tuned v1-Gewichte in v2-Architektur transferiert werden (gleicher Decoder, aehnlicher Encoder)
- **Ungetestet** — hohe Unsicherheit ob das funktioniert
- Wuerde erfordern: v1 trainieren → Gewichte extrahieren → v2 initialisieren → ONNX exportieren → testen

**Option 3: v2 Streaming direkt fine-tunen**
- `MoonshineStreamingForConditionalGeneration` hat `labels`-Parameter
- Flash-Attention Backend noetig
- Kein Toolkit, keine Referenz, niemand hat es oeffentlich gemacht
- Hohes Risiko, aber wenn es klappt: direkter Weg zum Ziel

**Option 4: Moonshine AI kommerziell**
- Anfragen ob sie ein deutsches Streaming-Modell trainieren koennen
- Wahrscheinlich teurer, aber Streaming wuerde funktionieren

### Empfehlung

**Start mit Option 2:** v1 Batch fine-tunen (erprobter Pfad, Community-Toolkit vorhanden), dann systematisch testen ob Gewichts-Transfer in v2 funktioniert. Parallel Option 4 anfragen fuer Preisvergleich.

**Fallback:** Option 1 (Batch-Modus in Hush) — funktional aber UX-Kompromiss.

---

## 5. Verfuegbare Deutsche Datasets

### Nutzbare Datasets

| Dataset | Stunden | Lizenz | Domain | Gender-Verteilung |
|---------|---------|--------|--------|-------------------|
| **MLS German** | ~1,995h (1,967h Train) | CC-BY-4.0 | Hoerbuecher (LibriVox) | ~balanciert (nicht exakt dokumentiert) |
| **Common Voice DE** | ~1,040h+ | CC-0 | Vorgelesene Saetze | Maennlich-dominiert (Exact Ratio aus juengsten Releases nicht oeffentlich) |
| **HUI-Audio-Corpus** | 326h | CC-0 | Hoerbuecher (122 Sprecher) | Nicht dokumentiert |
| **VoxPopuli DE** | 282h (+ 23.2K unlabeled) | CC-0 | EU-Parlament (2009-2020) | Nicht dokumentiert |
| **SWC German** | 386h total (249h aligned) | CC-BY-SA-4.0 | Wikipedia (339 Sprecher) | Nicht dokumentiert |
| **M-AILABS DE** | 237h | BSD-3-Clause | Hoerbuecher (LibriVox/Gutenberg) | Stark weiblich (separate M/F/Mixed Verzeichnisse) |
| **Nutzbar gesamt** | **~4,300h+** | | | |

### Ausgeschlossen

| Dataset | Stunden | Grund |
|---------|---------|-------|
| ~~ASR Bundestag~~ | ~~610h supervised + 1,038h unlabeled~~ | Bundestag-Nutzungsbedingungen: "Material darf nicht fuer gewerbliche oder kommerzielle Werbezwecke verwendet werden" — nicht kompatibel mit Apache/MIT Release |

### Dataset-Quellen

- MLS: [OpenSLR 94](https://www.openslr.org/94/) / [HuggingFace](https://huggingface.co/datasets/facebook/multilingual_librispeech) / [Paper (arXiv:2012.03411)](https://arxiv.org/abs/2012.03411)
- Common Voice: [Mozilla Data Collective](https://datacollective.mozillafoundation.org/) (seit Oktober 2025 exklusiv dort)
- HUI-Audio-Corpus: [OpenData IISYS](https://opendata.iisys.de/dataset/hui-audio-corpus-german/) / [Paper (arXiv:2106.06309)](https://arxiv.org/pdf/2106.06309)
- VoxPopuli: [HuggingFace](https://huggingface.co/datasets/facebook/voxpopuli) / [GitHub](https://github.com/facebookresearch/voxpopuli) / [Paper (arXiv:2101.00390)](https://ar5iv.labs.arxiv.org/html/2101.00390)
- SWC: [ZFDM Repository](https://www.fdr.uni-hamburg.de/record/1875) / [SWC Website](https://nats.gitlab.io/swc/)
- M-AILABS: [GitHub](https://github.com/imdatceleste/m-ailabs-dataset) / [CAITO Website](https://www.caito.de/2019/01/03/the-m-ailabs-speech-dataset/)
- ASR Bundestag: [Paper (arXiv:2302.06008)](https://arxiv.org/abs/2302.06008) / [OpenData IISYS](https://opendata.iisys.de/dataset/asr-bundestag/)

---

## 6. Iterativer Trainingsplan

### Prinzip: GPU-Zeit schrittweise hochfahren, nach jedem Schritt evaluieren

| Iteration | GPU-Zeit | Erwartung | Kosten (Vast.ai A100 ~$0.80/h) |
|-----------|----------|-----------|--------------------------------|
| **Proof of Concept** | 1h | Loss sinkt, Modell lernt deutsche Phoneme | ~$1 |
| **Erste Ergebnisse** | 5h | Einfache Saetze erkennbar, WER noch hoch | ~$4 |
| **Deutliche Verbesserung** | 10h | WER messbar, Vergleich mit Baseline moeglich | ~$8 |
| **Solides Modell** | 20h | Nahe am Community-FR-Referenzwert (21.8% WER) | ~$16 |
| **Optimiert** | 48h+ | Diminishing Returns erkennbar | ~$38+ |

### Training-Daten vs GPU-Zeit — Die Umrechnung

**Wichtig:** "Stunden Audio-Daten" und "Stunden GPU-Training" sind zwei verschiedene Dinge.

- **Training Data Hours** = Wie viel Audio dem Modell gefuettert wird (z.B. 300h Hoerbuecher)
- **GPU Training Hours** = Wie lange die GPU tatsaechlich rechnet
- **Epoch** = Das Modell sieht jeden Audio-Clip einmal

**Umrechnung bei Moonshine tiny (27M params) auf A100:**
- Training-Throughput: ~50-200x Echtzeit (abhaengig von Batch Size, Segment-Laenge)
- **1 Epoch ueber 300h Audio bei ~100x Echtzeit ≈ 3h GPU-Zeit**
- Typisches Fine-Tuning: 3-10 Epochs
- **Daumenregel: 300h Daten × 5 Epochs ≈ 15-20h GPU-Zeit**

| Audio-Daten | Epochs | GPU-Zeit (A100) | Kosten (Vast.ai) |
|-------------|--------|-----------------|-------------------|
| 100h | 3 | ~3-5h | ~$3-4 |
| 300h | 5 | ~15-20h | ~$12-16 |
| 500h | 10 | ~50-70h | ~$40-56 |

**Referenz:** pierre-cheneau FR-Modell: MLS French (aehnliche Datengroesse), ~24h GPU → 21.8% WER. Passt zur Daumenregel.

### Multi-GPU Skalierung

Data-Parallel Training (Batches auf mehrere GPUs verteilen) ist moeglich, skaliert bei 27M Params aber **nicht linear:**

| Setup | Wanduhrzeit | GPU-Stunden bezahlt | Kosten (Vast.ai) | Effizienz |
|-------|------------|---------------------|-------------------|-----------|
| 1× A100 | **20h** | 20h | **~$16** | 100% |
| 2× A100 | **11h** | 22h | ~$18 | ~80% |
| 4× A100 | **6h** | 24h | ~$19 | ~70% |
| 8× A100 | **4h** | 32h | ~$26 | ~50-60% |

**Warum nicht linearer Speedup?**
- **Gradient-Sync Overhead:** Nach jedem Step muessen alle GPUs Gradients austauschen. Bei 27M Params schnell (~100ms), aber summiert sich
- **Kommunikations-Bandbreite:** Innerhalb eines Nodes (NVLink) schnell, ueber Nodes (Netzwerk) langsamer
- **Batch Size skaliert mit:** 4 GPUs = 4× Batch Size. Zu grosse Batch Size schadet dem Training (Learning Rate muss angepasst werden)
- **27M ist winzig:** Ein einzelner A100 ist bei diesem Modell nicht mal ansatzweise ausgelastet — der Sync-Overhead wird prozentual gross

**Empfehlung: 1× A100 reicht.** 20h sind eine Nacht + halber Tag. Bei iterativem Training (1h → 5h → 10h → 20h) laeuft man sowieso nie 20h am Stueck. Fuer die Gender-/Sprachvergleichs-Experimente spaeter lieber **mehrere 1-GPU Jobs gleichzeitig** auf verschiedenen Maschinen — das skaliert linear ohne Overhead.

### Realistische Erwartungen: Was bekommt man fuer ~$16-20?

**Beste Referenz:** pierre-cheneau French Model — gleiche Architektur (Moonshine tiny 27M), aehnliche Daten (MLS), ~24h GPU → **21.8% WER**.

**Was 21.8% WER in der Praxis bedeutet:**

| WER | Praxis-Einordnung |
|-----|-------------------|
| 5-10% | Produktionsreif, fast fehlerfrei (Whisper large, Cloud-APIs) |
| 10-15% | Brauchbar, gelegentliche Fehler, Sinn immer erkennbar |
| 15-25% | Nutzbar fuer Notizen/Diktate, braucht gelegentlich Nachkorrektur |
| 25-40% | Grundstruktur erkennbar, viele Fehler |
| 40%+ | Unbrauchbar |

**Vergleich mit Whisper tiny auf Deutsch:** Whisper tiny (39M params, groesser als Moonshine tiny) erreicht je nach Benchmark ~25-35% WER auf Deutsch. Ein Moonshine tiny-DE mit 20-25% WER waere also **auf Whisper-tiny-Niveau oder besser** — mit kleinerem Modell.

**Fuer Hush als Diktier-App:** 20% WER ist **nutzbar aber nicht geil.** Live-Text stimmt meistens, aber regelmaessig falsche Woerter. Fuer schnelle Notizen OK, fuer wichtige Texte nervig. Deutlich besser als der aktuelle Zustand (englisches Modell = Unsinn bei Deutsch).

**Was die $16-20 NICHT koennen:**
- Whisper-large-Niveau (5-8% WER) — braucht viel groesseres Modell oder massiv mehr Training
- Streaming — die $16-20 ergeben ein Batch-Modell. Streaming-Konvertierung ist offene Frage #1
- Optimiertes Modell — HP-Tuning, Gender-Experimente, Mono vs Bilingual brauchen mehrere Runs

**Realistischer Gesamt-Budgetplan:**

| Phase | Was | Kosten |
|-------|-----|--------|
| Proof of Concept | LoRA, 100h, Kaggle | **$0** |
| Erstes solides Modell | Full FT, 300h, 1× A100 | **~$16** |
| Optimierung (3-4 Runs) | HP-Tuning, Gender-Mix, Mono vs Bilingual | **~$40-60** |
| **Gesamt bis Paper-ready** | | **~$60-80** |

### Evaluations-Protokoll nach jeder Iteration

1. **WER messen** auf FLEURS-DE Test-Set (standardisiert, vergleichbar)
2. **Beispiel-Transkriptionen loggen** — 10 repraesentative Samples (verschiedene Sprecher, Laengen, Themen)
3. **Loss-Kurve pruefen** — Training Loss + Validation Loss, Overfit-Check
4. **Entscheidung:** Weiter trainieren, Hyperparameter anpassen, oder Abbruch bei Plateau

### Sprachvergleich (nach stabilem Modell)

Nach Erreichen eines soliden WER-Werts: zwei Varianten trainieren und vergleichen.

| Variante | Trainingsdaten | Hypothese |
|----------|---------------|-----------|
| A: Monolingual DE | Nur deutsche Daten | Besser fuer 27M params (Flavors-Paper Referenz) |
| B: Bilingual DE+EN | 80% DE + 20% EN Mix | Behalt EN-Faehigkeit, evtl. schlechter fuer DE |

**Referenz:** Das "Flavors of Moonshine"-Paper fand, dass fuer **27M Parameter monolinguale Modelle besser performen als multilinguale**. Das spricht fuer Variante A.

> Quelle: [Flavors of Moonshine (arXiv:2509.02523)](https://arxiv.org/abs/2509.02523)

### Gender Bias Analyse — Zentraler Paper-Angle

**Bekanntes Problem:** ASR-Trainingsdaten sind stark maennlich-dominiert. Deutsche Datasets zeigen das deutlich:

| Dataset | Gender-Verteilung | Anmerkung |
|---------|-------------------|-----------|
| Common Voice DE | Stark maennlich | Typisch fuer CV (Crowdsourced, mehr maennliche Contributor) |
| M-AILABS DE | Stark weiblich | Separate M/F Verzeichnisse, wenige Sprecher |
| MLS German | ~Balanciert | Bewusst kuratiert |

**Referenz-Literatur:**
- **Agarwal & Zesch (2021):** "Robustness of end-to-end Automatic Speech Recognition Models" (KONVENS 2021) — zeigten Gender-Effekte bei deutschem ASR mit Mozilla DeepSpeech. Quelle: [ACL Anthology](https://aclanthology.org/2021.konvens-1.18/)
- **"Exploring Gender Disparities in ASR" (arXiv:2502.18434):** Baseline Whisper zeigt **WER 11.69% fuer Frauen vs 9.07% fuer Maenner** — 2.62 Prozentpunkte Gap. Optimale Fairness bei **60-70% weiblicher Repraesentation** in Trainingsdaten. Quelle: [arXiv:2502.18434](https://arxiv.org/html/2502.18434v1)

**Benchmark-Design fuer das Paper:**

1. **WER getrennt nach Gender** messen: Male WER, Female WER, Overall WER
2. **Verschiedene Training-Mixes:**
   - Male-Only (Common Voice DE male subset)
   - Female-Only (M-AILABS weiblich)
   - Natural Distribution (ungewichtet)
   - Balanced (MLS + gezielte Augmentation)
3. **Zeigen:** Wie bewusst balanciertes Training die Gender-Gap schliesst
4. **Vergleich mit Whisper-tiny** (unbekannter Gender-Mix in Trainingsdaten)
5. **M-AILABS als Female-Evaluationsset** — saubere Audiobook-Qualitaet, stark weiblich

---

## 7. Datenmengen-Empfehlung

### Sweet Spot: 200-500 Stunden Audio

**Referenzen:**
- Community FR-Modell (pierre-cheneau): MLS Franzoesisch, ~24h GPU → 21.8% WER
- Flavors of Moonshine: 15K-94K Stunden (from-scratch, NICHT Fine-Tuning — anderer Kontext)
- Standard Fine-Tuning Best Practice: 100-500h fuer encoder-decoder ASR-Modelle

**Empfohlener Start:**
1. **MLS German** als primaere Quelle (1,967h Train verfuegbar, CC-BY-4.0)
2. **Subset von 300h** fuer erstes solides Training
3. Bei Bedarf ergaenzen mit Common Voice DE und VoxPopuli fuer Domain-Diversitaet

**Warum nicht alles auf einmal?**
- Mehr Daten ≠ automatisch besser bei Fine-Tuning (vs from-scratch)
- Diminishing Returns setzen frueh ein bei einem 27M-Modell
- Iteratives Hochfahren erlaubt Kosten-Kontrolle

---

## 8. Training-Tools & Plattformen

### Empfohlener Stack

| Phase | Tool | Warum |
|-------|------|-------|
| **Prototyping** | Kaggle (gratis, 30h GPU/Woche) oder Colab Pro ($10/mo) | Kein Risiko, schneller Start |
| **Training** | Modal.com (~$2.10/h A100 40GB) oder RunPod ($1.29/h A100) | Beste DX, per-Second Billing |
| **Kostenoptimierung** | Vast.ai (~$0.66-0.80/h A100 Spot) | Guenstigste Option, etwas mehr Setup |
| **Experiment-Tracking** | Weights & Biases (gratis) | Loss-Kurven, HP-Vergleich, Reproduzierbarkeit |
| **HP-Tuning** | W&B Sweeps oder Optuna | Automatische Hyperparameter-Suche |
| **Script-Iteration** | Claude Code | Training-Logs analysieren, Scripts iterieren |

### Kostenmatrix

| Szenario | Daten | GPU-Zeit (A100) | Plattform | Kosten |
|----------|-------|-----------------|-----------|--------|
| Quick Experiment (LoRA, 3 Epochs) | 100h | ~3-5h | Kaggle gratis | **$0** |
| Solides Modell (Full FT, 5 Epochs) | 300h | ~15-20h | Vast.ai Spot | **~$12-16** |
| Optimiert (Full FT, 10 Epochs) | 500h | ~50-70h | Vast.ai Spot | **~$40-56** |
| HP-Tuning + Gender + Mono/Bi (4-5 Runs) | 300h | ~80-100h total | Vast.ai Spot | **~$60-80** |
| Zero-Hassle (Streaming) | — | — | Moonshine AI kommerziell | **Unbekannt** |

*Siehe Section 6 "Training-Daten vs GPU-Zeit" fuer die Umrechnung Audio-Stunden → GPU-Stunden.*

### Plattform-Details

**Modal.com:**
- A100 80GB: ~$2.50/h | A100 40GB: ~$2.10/h
- Per-Second Billing, $30/Monat Frei-Credits
- Quelle: [modal.com/pricing](https://modal.com/pricing)

**RunPod:**
- A100 80GB: ab $1.29/h (Community) bis $2.72/h (Secure On-Demand)
- Per-Second Billing
- Quelle: [runpod.io/pricing](https://www.runpod.io/pricing)

**Vast.ai:**
- A100 40GB: ab ~$0.66/h | A100 80GB: ab ~$0.80/h
- Marketplace/Spot Pricing, variiert
- Quellen: [vast.ai/pricing/gpu/A100-PCIE](https://vast.ai/pricing/gpu/A100-PCIE), [vast.ai/pricing/gpu/A100-SXM4](https://vast.ai/pricing/gpu/A100-SXM4)

**Kaggle:**
- 30h/Woche gratis GPU (T4 oder P100)
- Max 9h pro Session
- Quelle: [kaggle.com/docs/efficient-gpu-usage](https://www.kaggle.com/docs/efficient-gpu-usage)

**Google Colab:**
- Pro: $9.99/mo | Pro+: $49.99/mo
- Pay-as-you-go: $9.99 pro 100 Compute Units (~8.5h T4, ~1.6h A100)
- Quelle: [colab.research.google.com/signup](https://colab.research.google.com/signup)

---

## 9. Lizenzen & Rechtliches

### Dataset-Lizenz-Matrix

| Dataset | Lizenz | Kommerziell OK | Open-Source Modell (Apache/MIT) | Attribution erforderlich |
|---------|--------|:-:|:-:|---|
| MLS German | CC-BY-4.0 | JA | JA | Pratap et al. 2020 zitieren, CC-BY-4.0 Link, "used for training" |
| Common Voice DE | CC-0 | JA | JA | Keine (Zitat als Best Practice) |
| HUI-Audio-Corpus | CC-0 | JA | JA | Keine (Zitat als Best Practice) |
| VoxPopuli DE | CC-0 | JA | JA | Keine (Zitat als Best Practice) |
| SWC German | CC-BY-SA-4.0 | JA | JA | Attribution + gleiche Lizenz fuer Adaptionen |
| M-AILABS DE | BSD-3-Clause | JA | JA | Copyright Notice im Model Card |
| ~~ASR Bundestag~~ | Bundestag ToS | **NEIN** | **NEIN** | **AUSGESCHLOSSEN** |

### CC-BY-4.0 Pflichten (MLS German)

Im Model Card und Paper:
- Pratap et al. 2020 zitieren
- CC-BY-4.0 Lizenzlink angeben
- "Used for model training" vermerken
- "Changes made: audio preprocessed for ASR fine-tuning"

### CC-BY-SA-4.0 Besonderheit (SWC German)

ShareAlike greift nur wenn "works or adaptations of works are publicly shared". Die CC-Guidance ist unklar ob Modellgewichte als "Adaptation" gelten. Konservativ: im Model Card die SWC-Nutzung dokumentieren und CC-BY-SA-4.0 referenzieren.

### CC Mai 2025 Guidance zu AI-Training

Creative Commons publizierte am 15. Mai 2025 "Understanding CC Licenses and AI Training: A Legal Primer":

- **Kernaussage:** "AI training is often permitted by copyright. This means that the CC license conditions have limited application to machine reuse."
- **Modellgewichte als Derivative Works:** Nicht definitiv geklaert — "complex and jurisdiction-dependent"
- **Attribution (BY):** Kann "a simple link to the source of the dataset" sein
- **NoDerivatives (ND):** Sollte respektiert werden — ND-Daten nicht fuer Training nutzen
- **NonCommercial (NC):** Gilt fuer "all uses requiring permission" — NC-Daten ausschliessen
- **Praktisch:** Alle unsere Datasets sind CC-0, CC-BY, CC-BY-SA, oder BSD — keine NC/ND-Probleme

> Quellen: [CC Blog (Mai 2025)](https://creativecommons.org/2025/05/15/understanding-cc-licenses-and-ai-training-a-legal-primer/) | [CC Detailed Guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)

### Eigene Aufnahmen

Rechtlich am saubersten: Du bist Datensubjekt und -controller. Kein GDPR-Problem, kein Drittparteien-Consent. Dokumentation der Eigenverarbeitung reicht.

---

## 10. Export-Pipeline

### PyTorch → ONNX → .ort → Hush

```
Fine-tuned PyTorch Model
        │
        ▼
   [ONNX Export]  ←── HF Optimum CLI oder torch.onnx.export(dynamo=True)
        │               optimum-cli export onnx --model <model> output_dir/
        ▼
   [Quantisierung]  ←── onnx-shrink-ray (Weight-Only int8)
        │                pip install onnx-shrink-ray
        │                Reduziert auf ~30% der Original-Groesse
        │                Float32-Berechnungen bleiben erhalten
        ▼
   [.ort Konvertierung]  ←── OnnxRuntime convert_onnx_models_to_ort
        │                     Optimization Level: basic (fuer Mobile)
        │                     Memory-Mappable Flatbuffer Format
        ▼
   Drop-in: models/moonshine/<model-id>/
        │
        ├── encoder.ort
        ├── decoder_kv.ort
        ├── cross_kv.ort
        ├── adapter.ort        (nur v2 Streaming)
        ├── frontend.ort
        ├── streaming_config.json
        └── tokenizer.bin
```

### Tools

- **ONNX Export:** `optimum-cli export onnx` oder `torch.onnx.export(..., dynamo=True)`
- **Quantisierung:** [onnx-shrink-ray](https://github.com/usefulsensors/onnx_shrink_ray) (von Pete Warden/Moonshine AI) — 8-bit Weight-Only, kein Accuracy-Verlust messbar
- **ORT-Konvertierung:** [OnnxRuntime Tools](https://onnxruntime.ai/docs/performance/model-optimizations/ort-format-models.html) — `convert_onnx_models_to_ort` mit `--optimization_level basic`
- **pierre-cheneau Toolkit:** Hat eigenes `convert_for_deployment.py` Script fuer den kompletten Pipeline-Durchlauf

### Existierende ONNX-Modelle als Referenz

- `onnx-community/moonshine-base-ONNX` auf HuggingFace
- `sherpa-onnx-moonshine-tiny-en-int8` (int8-quantisiert, sofort nutzbar)

---

## 11. Offene Fragen & Risiken

### Kritisch (Blocker)

| # | Frage | Risiko | Mitigation |
|---|-------|--------|------------|
| 1 | **Streaming-Kompatibilitaet:** Funktioniert ein fine-tuned v1-Modell mit v2-Streaming-Architektur? | Hoch — v2 hat andere Encoder-Architektur (Sliding-Window) | v2 direkt fine-tunen testen; Moonshine AI kontaktieren; Fallback: Batch-Modus |
| 2 | **SDK Custom Models:** Laed das Moonshine SDK v0.0.48 custom .ort Modelle? `loadFromFiles` nimmt Pfad + Arch-Konstante. | Mittel — Arch-Konstante ist hardcoded `TINY_STREAMING` | SDK-Source pruefen; Arch-Konstante evtl. anpassbar |
| 3 | **Tokenizer-Kompatibilitaet:** Kann der Llama-BPE mit deutschem Text umgehen? | Niedrig — Byte-Level BPE kann alles, nur weniger effizient | Token-Laengen-Tests mit deutschem Corpus |

### Wichtig (kein Blocker)

| # | Frage | Status |
|---|-------|--------|
| 4 | ELF-Alignment: Muss der Fix auch fuer custom Modelle greifen? | Ja — betrifft SDK `.so`, nicht Modell-Dateien. Fix greift global. |
| 5 | HuggingFace Transformers Version: Brauchen wir v5.x fuer MoonshineStreaming? | `MoonshineStreamingForConditionalGeneration` ist seit Feb 2026 verfuegbar. Exakte Version pruefen. |
| 6 | Common Voice DE: Exakte Stundenzahl und Gender-Ratio der aktuellen Version? | Seit Oktober 2025 nur ueber Mozilla Data Collective verfuegbar, HF-Seiten leer. Muss manuell geprueft werden. |

---

## 12. Publikations-Strategie

### Format & Venue

**Format:** Technical Report / Short Paper fuer **arXiv** (cs.CL oder cs.SD)

### Titel-Idee

> **"Moonshine-DE: Gender-Fair German ASR on the Edge — Fine-Tuning, Evaluation, and Mobile Deployment of a 27M Parameter Model"**

### Story / Narrative

Open-Source App (Hush) braucht deutsches On-Device-ASR → kein Moonshine-DE existiert → wir bauen es selbst → entdecken dabei den massiven Gender Bias in deutschen ASR-Datasets → trainieren bewusst fair → hier ist wie, hier sind die Ergebnisse, hier ist das Modell.

### Unique Angles

1. **Erstes deutsches Moonshine-Modell** (Open Source)
2. **Gender Bias Analyse:** WER Male vs Female bei verschiedenen Training-Mixes — quantifiziert fuer Deutsch
3. **Iterative Training-Effizienz:** Wie viel GPU-Zeit braucht ein brauchbares Modell wirklich? (Kosten-Transparenz)
4. **End-to-End Pipeline:** Von Training bis Mobile Deployment, vollstaendig reproduzierbar

### Paper-Struktur (Entwurf)

1. **Introduction** — Motivation (Hush, On-Device, kein DE-Modell), Beitraege
2. **Related Work** — Moonshine, Whisper, Flavors-Paper, Gender Bias Literatur
3. **Dataset Curation** — Auswahl, Preprocessing, Gender-Breakdown pro Dataset
4. **Training Setup** — v1 Batch Fine-Tuning, Hyperparameter, Curriculum Learning
5. **Iterative Efficiency** — WER vs GPU-Stunden Kurve, Kosten pro Iteration
6. **Gender Fairness Analyse** — Male WER vs Female WER, verschiedene Training-Mixes
7. **Monolingual vs Bilingual** — DE-only vs DE+EN, WER-Vergleich
8. **Benchmarks** — WER gegen Whisper-tiny-de, Original Moonshine-EN, Flavors-Modelle
9. **Mobile Deployment** — ONNX → .ort → Android, Latenz/Groesse auf Pixel 9 Pro
10. **Discussion** — Streaming-Problem, Tokenizer-Effizienz, Limitationen
11. **Conclusion** — Ergebnisse, Open-Source Release, naechste Schritte

### Begleit-Material

- **HuggingFace Model Card:** moonshine-tiny-de + moonshine-tiny-de-balanced
- **GitHub Repo:** Training-Scripts, Configs, Daten-Preprocessing, Evaluations-Scripts
- **Hype-Kanaele:** arXiv, HuggingFace, Reddit (r/MachineLearning, r/speechrecognition), Hacker News, Twitter/X

### Dokumentation waehrend des Trainings

Alle Entscheidungen, Fehlschlaege, Iterationen festhalten. Macht das Paper authentischer und nuetzlicher als ein nur-Ergebnis-Report.

---

## 13. Naechste Schritte

### Phase 1: Validierung (vor GPU-Kosten)

- [ ] **SDK-Test:** Moonshine SDK v0.0.48 mit custom .ort Dateien testen — laed `loadFromFiles` beliebige Modelle?
- [ ] **Tokenizer-Test:** Deutsche Saetze durch Llama-BPE tokenisieren, Token-Effizienz messen
- [ ] **pierre-cheneau Toolkit** forken und mit kleinem DE-Dataset (~10h) lokal testen

### Phase 2: Daten-Vorbereitung

- [ ] **MLS German** herunterladen (1,967h Train)
- [ ] **Common Voice DE** von Mozilla Data Collective herunterladen
- [ ] Preprocessing: Format-Normalisierung, Segmentierung, Gender-Labels wo verfuegbar
- [ ] 300h-Subset kuratieren (balanced Gender, diverse Domains)

### Phase 3: Training

- [ ] **LoRA Proof of Concept** auf Kaggle (gratis) — 1h GPU, Loss-Check
- [ ] **Solides Training** auf Modal/RunPod — 20h GPU, WER-Messung
- [ ] **Gender-Experimente** — verschiedene Training-Mixes, WER Male/Female vergleichen
- [ ] **Monolingual vs Bilingual** — DE-only vs DE+EN

### Phase 4: Export & Integration

- [ ] ONNX-Export des besten Modells
- [ ] .ort-Konvertierung + int8-Quantisierung
- [ ] Drop-in in Hush `models/moonshine/tiny-de/`
- [ ] Streaming-Kompatibilitaet testen (oder Batch-Fallback implementieren)

### Phase 5: Evaluation & Paper

- [ ] Finale WER-Benchmarks (FLEURS-DE, eigenes Test-Set)
- [ ] Gender Fairness Metriken berechnen
- [ ] Paper schreiben
- [ ] arXiv einreichen
- [ ] Modell auf HuggingFace veroeffentlichen

---

## Anhang: Quellen-Verzeichnis

### Papers

| Kurzreferenz | Vollstaendige Referenz | Link |
|-------------|----------------------|------|
| Moonshine v1 | Evan King et al., "Moonshine: Speech Recognition for Live Transcription and Voice Commands", 2024 | [arXiv:2410.15608](https://arxiv.org/html/2410.15608v1) |
| Moonshine v2 | "Moonshine v2: Streaming Speech Recognition", 2026 | [arXiv:2602.12241](https://arxiv.org/html/2602.12241v1) |
| Flavors | Evan King et al., "Flavors of Moonshine: Tiny Specialized ASR Models for Edge Devices", 2025 | [arXiv:2509.02523](https://arxiv.org/abs/2509.02523) |
| MLS | V. Pratap et al., "MLS: A Large-Scale Multilingual Dataset for Speech Research", 2020 | [arXiv:2012.03411](https://arxiv.org/abs/2012.03411) |
| VoxPopuli | C. Wang et al., "VoxPopuli: A Large-Scale Multilingual Speech Corpus", 2021 | [arXiv:2101.00390](https://ar5iv.labs.arxiv.org/html/2101.00390) |
| HUI-Audio | "HUI-Audio-Corpus-German", 2021 | [arXiv:2106.06309](https://arxiv.org/pdf/2106.06309) |
| ASR Bundestag | "ASR Bundestag", 2023 | [arXiv:2302.06008](https://arxiv.org/abs/2302.06008) |
| Agarwal & Zesch | A. Agarwal, T. Zesch, "Robustness of E2E ASR Models", KONVENS 2021 | [ACL Anthology](https://aclanthology.org/2021.konvens-1.18/) |
| Gender Disparities | "Exploring Gender Disparities in ASR", 2025 | [arXiv:2502.18434](https://arxiv.org/html/2502.18434v1) |

### Tools & Repos

| Tool | Link |
|------|------|
| pierre-cheneau/finetune-moonshine-asr | [GitHub](https://github.com/pierre-cheneau/finetune-moonshine-asr) |
| onnx-shrink-ray | [GitHub](https://github.com/usefulsensors/onnx_shrink_ray) |
| HF Moonshine Docs | [HuggingFace](https://huggingface.co/docs/transformers/en/model_doc/moonshine) |
| HF Moonshine Streaming Docs | [HuggingFace](https://huggingface.co/docs/transformers/model_doc/moonshine_streaming) |
| ORT Format Docs | [OnnxRuntime](https://onnxruntime.ai/docs/performance/model-optimizations/ort-format-models.html) |
| CC AI Training Guidance | [Creative Commons](https://creativecommons.org/2025/05/15/understanding-cc-licenses-and-ai-training-a-legal-primer/) |

### Plattformen

| Plattform | Link |
|-----------|------|
| Modal.com | [modal.com/pricing](https://modal.com/pricing) |
| RunPod | [runpod.io/pricing](https://www.runpod.io/pricing) |
| Vast.ai | [vast.ai](https://vast.ai/) |
| Kaggle | [kaggle.com](https://www.kaggle.com/) |
| Moonshine AI | [moonshine.ai](https://www.moonshine.ai/) |

---

## Iteration 1 — PoC Setup & Ergebnisse

> **Datum:** 2026-03-02 | **Status:** Vorbereitet, noch nicht ausgefuehrt

### Dateien erstellt

```
moonshine-de/
├── configs/
│   └── mailabs_german_poc.yaml       # Training-Config fuer T4 16GB
├── scripts/
│   └── prepare_mailabs.py            # M-AILABS → HuggingFace Dataset Konverter
└── notebooks/
    └── moonshine_de_poc_kaggle.ipynb  # Komplettes Kaggle Notebook (Setup → Train → Eval)
```

### Config-Entscheidungen

| Parameter | Wert | Begruendung |
|-----------|------|-------------|
| Batch Size | 8 | T4 16GB VRAM — konservativ mit Gradient Checkpointing |
| Gradient Accum | 8 | Effective Batch = 64 (gleich wie FR-Referenz) |
| Learning Rate | 5e-5 | Konservativ fuer PoC (FR nutzte 3e-4 auf RTX 2060) |
| Max Steps | 200 | ~3 Epochs ueber 15h Subset |
| Warmup | 20 Steps | ~10% der Trainingsschritte |
| Optimizer | schedule_free_adamw | Aus FR-Referenz uebernommen |
| FP16 | Ja | Pflicht fuer T4 |
| Curriculum | Nein | PoC — einfach halten |

### Notebook-Aufbau

1. **Setup** — Toolkit klonen, Dependencies installieren
2. **Daten** — M-AILABS herunterladen, ~15h Subset auswaehlen, zu HF Dataset konvertieren
3. **Config** — YAML schreiben
4. **Training** — `python train.py` + Fallback-Zelle mit direktem Seq2SeqTrainer
5. **Evaluation** — WER berechnen, 10 Beispiel-Transkriptionen, Vergleich Base vs Fine-tuned
6. **Metriken** — TensorBoard, Loss-Kurve, Zusammenfassung
7. **Output** — Checkpoint + Logs zum Download sichern

### Naechste Schritte nach Ausfuehrung

- [ ] Notebook auf Kaggle hochladen und ausfuehren
- [ ] Ergebnisse hier dokumentieren (WER, Loss-Kurve, Beispiel-Outputs)
- [ ] Entscheiden: Skalieren auf volle M-AILABS (237h) oder MLS German (300h Subset)
- [ ] GPU-Plattform fuer Iteration 2 waehlen (Vast.ai A100 wahrscheinlich)
