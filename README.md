# Hybrid Grocery Ingredient & Additive Scanner

A hybrid AI pipeline that reads ingredient lists from packaged food photos and flags high-risk additives, hidden sugars, artificial sweeteners, and preservatives using a transparent, position-weighted scoring engine.

Built for the **Introduction to Artificial Intelligence** course.

## Why Hybrid Architecture?

- **Pure Traditional OCR** struggles with glossy, curved, and wrinkled food packaging.
- **Pure Vision LLM** acts as a black box and can give inconsistent health judgments.
- **Our Hybrid Approach** separates perception from reasoning: a Vision model handles *only* raw text transcription, while a deterministic Python rule engine handles parsing, fuzzy matching, and transparent scoring.

## System Pipeline

1. **Image Preprocessing:** Resizes uploaded photos (`1280px` max) via Pillow for fast inference.
2. **Resilient Vision OCR:** Uses Google Gemini Flash models with an automatic multi-model fallback chain and timeout protection to prevent API downtime during live use.
3. **Structure-Aware Parsing:** Splits top-level ingredients while preserving nested parentheses (e.g., `Vegetable Oil (Palm, Sunflower)`) and Turkish decimal commas (`%7,3`).
4. **Fuzzy Matching & Context Filtering:** Matches tokens against a curated 40-item additive database (`additives.json`) using `RapidFuzz` (threshold ≥ 84%), normalized E-codes (`E 250` → `e250`), safe-ingredient guards (e.g., preventing `ascorbic acid` from matching `sorbic acid`), and negation handling (`şeker ilavesiz`, `doğal aroma`).
5. **Position-Weighted Scoring:** Food labels list ingredients in descending order by weight. Detected additives in the top 3 positions receive a **1.5x** penalty multiplier; ranks 4–6 receive **1.2x**.

## Error Analysis & Iteration

| Stage | Key Finding | Engineering Fix | Result |
| :--- | :--- | :--- | :--- |
| **v1 → v2** | Hazelnut spread scored `92/100` because `Palm` inside parentheses and rank-1 `Sugar` were missed. | Added parenthesis-aware rank tracking, 40-item database, and position multipliers. | Score corrected to `48/100` (High Risk). |
| **v2.0 → v2.1** | 2 False Positives on benchmark: `ascorbic acid` (Vitamin C) fuzzy-matched `sorbic acid` (91%), and `natural flavor` triggered `artificial flavor`. | Added safe-token whitelist and natural vs. nature-identical flavor filter. | Precision jumped from `94.4%` to `100.0%`. |

## Evaluation Results

| Benchmark | Products | TP / FP / FN | Precision | Recall | F1-Score | Fuzzy Saves | Avg. Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Controlled Text Set (v2.1)** | 12 | 34 / 0 / 0 | 100.0% | 100.0% | 100.0% | 4 items | Offline (< 0.1s) |
| **Real Packaging Photos (End-to-End)** | 5 | 21 / 0 / 0 | 100.0% | 100.0% | 100.0% | 2 items | 3.79s / image |

*Real-world fuzzy rescues included catching manufacturer/OCR spelling variations such as `Karragenan` (94%) and `Glukoz Şurubu` (92%).*

## Project Structure

```text
.
├── app.py                # Streamlit web interface & model fallback logic
├── analyser.py           # Hybrid parsing, fuzzy matching & scoring engine
├── additives.json        # Curated 40-item additive & E-code database
├── evaluate.py           # Automated Precision / Recall / F1 evaluation script
├── test_dataset.json     # 12-product controlled text benchmark
├── image_dataset.json    # 5-product real photo benchmark
├── requirements.txt      # Python dependencies
└── .env.example          # Environment variable template