import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
from analyser import analyze_ingredients

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

OCR_PROMPT = (
    "Bu fotoğraftaki gıda ürününün SADECE 'İçindekiler' (Ingredients) "
    "kısmındaki metni eksiksiz oku ve virgülle ayrılmış düz metin olarak döndür. "
    "Yorum yapma, özetleme, başlık ekleme. "
    "Eğer içindekiler kısmı okunamıyorsa sadece 'OKUNAMADI' yaz."
)


def extract_from_image(client, image_path: Path) -> tuple[str, str, float]:
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.thumbnail((1280, 1280))

    t0 = time.perf_counter()
    errors = []
    for model_name in MODEL_CANDIDATES:
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(
                client.models.generate_content,
                model=model_name,
                contents=[OCR_PROMPT, image],
            )
            response = future.result(timeout=20)
            text = (response.text or "").strip()
            if text:
                return text, model_name, time.perf_counter() - t0
        except TimeoutError:
            errors.append(f"{model_name}: timeout")
        except Exception as e:
            errors.append(f"{model_name}: {e}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    raise RuntimeError(" | ".join(errors))


def evaluate(dataset_path: str, mode: str, output_csv: str) -> None:
    with open(Path(dataset_path), "r", encoding="utf-8") as f:
        dataset = json.load(f)

    client = None
    if mode == "images":
        from google import genai
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit(".env dosyasında GEMINI_API_KEY bulunamadı.")
        client = genai.Client(api_key=api_key)

    total_tp = total_fp = total_fn = 0
    exact_product_matches = 0
    fuzzy_catches = 0
    latencies = []
    rows = []

    print(f"\n=== DEĞERLENDİRME BAŞLADI (Mod: {mode.upper()}) ===\n")

    evaluated_count = 0
    for item in dataset:
        pid = item["id"]
        name = item["product"]
        expected = set(item["expected_additives"])
        used_model = "offline-text"
        latency = 0.0

        if mode == "images":
            img_rel = item.get("image", "").strip()
            if not img_rel:
                continue
            img_path = Path(img_rel)
            if not img_path.exists():
                print(f"[ATLANDI] {pid} ({name}) -> Fotoğraf bulunamadı: {img_rel}")
                continue
            try:
                raw_text, used_model, latency = extract_from_image(client, img_path)
                latencies.append(latency)
            except Exception as e:
                print(f"[HATA] {pid} ({name}) -> OCR başarısız: {e}")
                continue
        else:
            raw_text = item["raw_text"]

        evaluated_count += 1
        result = analyze_ingredients(raw_text)
        predicted = {f["name"] for f in result["findings"]}
        fuzzy_in_item = [f for f in result["findings"] if f["confidence"] < 100]
        fuzzy_catches += len(fuzzy_in_item)

        tp_set = expected & predicted
        fp_set = predicted - expected
        fn_set = expected - predicted

        total_tp += len(tp_set)
        total_fp += len(fp_set)
        total_fn += len(fn_set)

        is_exact = (len(fp_set) == 0 and len(fn_set) == 0)
        if is_exact:
            exact_product_matches += 1

        status = "TAM İSABET" if is_exact else "HATA VAR"
        print(f"[{status}] {pid} - {name} | Skor: {result['score']}/100 ({result['verdict']})")
        if fp_set:
            print(f"   + Yanlış Alarm (FP): {', '.join(sorted(fp_set))}")
        if fn_set:
            print(f"   - Gözden Kaçan (FN): {', '.join(sorted(fn_set))}")
        if fuzzy_in_item:
            fz_txt = ", ".join(f"{f['name']} (%{f['confidence']})" for f in fuzzy_in_item)
            print(f"   ~ Fuzzy Yakalama: {fz_txt}")

        rows.append({
            "ID": pid,
            "Urun": name,
            "Mod": used_model,
            "Sure_sn": f"{latency:.2f}",
            "Skor": result["score"],
            "Durum": result["verdict"],
            "TP": len(tp_set),
            "FP": len(fp_set),
            "FN": len(fn_set),
            "Tam_Isabet": "Evet" if is_exact else "Hayir",
            "Yanlis_Alarmlar": "; ".join(sorted(fp_set)),
            "Gozden_Kacanlar": "; ".join(sorted(fn_set)),
        })

    if evaluated_count == 0:
        print("Değerlendirilecek ürün bulunamadı. (--mode images için dataset'teki 'image' alanlarını doldur.)")
        return

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 1.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    exact_acc = exact_product_matches / evaluated_count

    print("\n" + "=" * 48)
    print(f"Test Edilen Ürün Sayısı : {evaluated_count}")
    print(f"TP / FP / FN            : {total_tp} / {total_fp} / {total_fn}")
    print(f"Precision (Kesinlik)    : %{precision * 100:.1f}")
    print(f"Recall (Duyarlılık)     : %{recall * 100:.1f}")
    print(f"F1-Score                : %{f1 * 100:.1f}")
    print(f"Tam İsabetli Ürün Oranı : %{exact_acc * 100:.1f} ({exact_product_matches}/{evaluated_count})")
    print(f"Fuzzy Matching Kurtarma : {fuzzy_catches} madde")
    if latencies:
        print(f"Ortalama Okuma Süresi   : {sum(latencies)/len(latencies):.2f} sn")
    print("=" * 48)

    with open(Path(output_csv), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDetaylı tablo kaydedildi -> {output_csv}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="test_dataset.json")
    parser.add_argument("--mode", choices=["text", "images"], default="text")
    parser.add_argument("--out", default="eval_results.csv")
    args = parser.parse_args()
    evaluate(args.dataset, args.mode, args.out)