import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener()

from dotenv import load_dotenv
from google import genai
from analyser import analyze_ingredients

load_dotenv()

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

MAX_FILE_MB = 15

TEXTS = {
    "tr": {
        "title": "Market Ürünü İçerik Tarayıcısı",
        "subtitle": "Hibrit Mimari v2: Vision OCR + Sıra Ağırlıklı Katkı Analiz Motoru",
        "api_key_missing": ".env dosyasında GEMINI_API_KEY bulunamadı. Lütfen anahtarını ekle.",
        "err_empty": "Dosya boş geldi (0 KB). Fotoğraf tam aktarılamadı, tekrar seçmeyi dene.",
        "err_too_large": "Fotoğraf çok büyük ({size_mb:.1f} MB). En fazla {max_mb} MB destekleniyor. Fotoğrafın ekran görüntüsünü alıp yükleyebilirsin.",
        "err_unidentified": "'{name}' dosyası fotoğraf olarak okunamadı. Desteklenmeyen veya bozuk bir format olabilir; ekran görüntüsü alıp yüklemeyi dene.",
        "err_unexpected": "Fotoğraf açılırken beklenmeyen bir sorun çıktı ({err_type}).",
        "api_429": "Günlük ücretsiz okuma kotası dolmuş görünüyor. Birkaç dakika sonra tekrar dene.",
        "api_503": "Yapay zeka sunucusu şu an çok yoğun. 10–15 saniye bekleyip tekrar dene.",
        "api_timeout": "Sunucu zaman aşımına uğradı. İnternet bağlantın zayıf olabilir, tekrar dene.",
        "api_network": "İnternet bağlantısı koptu. Bağlantıyı kontrol edip tekrar dene.",
        "api_generic": "Yapay zeka modellerinden yanıt alınamadı. Birkaç saniye sonra tekrar dene.",
        "input_mode_label": "Fotoğraf yükleme yöntemi",
        "mode_upload": "Galeriden Yükle",
        "mode_camera": "Kamerayla Çek",
        "uploader_label": "Ürünün 'İçindekiler' kısmının net bir fotoğrafını seç",
        "uploader_tip": "İpucu: Seçim sonrası aşağıda dosya adı görünmüyorsa telefonun tarayıcıyı yenilemiş demektir; bir kez daha seçebilir veya üstten 'Kamerayla Çek' seçeneğini kullanabilirsin.",
        "camera_label": "İçindekiler yazısını netleştirip çek",
        "camera_tip": "İpucu: Çok küçük yazılarda odaklanmazsa normal kamerayla çekip 'Galeriden Yükle'den seçebilirsin.",
        "load_failed": "Fotoğraf yüklenemedi: {error}",
        "photo_ready": "Fotoğraf yüklendi ({size_mb:.1f} MB) — Analize hazır.",
        "analyze_btn": "İçeriği Analiz Et",
        "view_photo": "Yüklenen fotoğrafı gör",
        "prog_prep": "Fotoğraf yapay zekaya hazırlanıyor...",
        "prog_ocr_first": "Yapay zeka içindekiler yazısını okuyor (3–5 sn)...",
        "prog_ocr_retry": "İlk model yanıt vermedi, yedek model deneniyor ({idx}/{total})...",
        "prog_calc": "Katkı maddeleri ve risk skoru hesaplanıyor...",
        "prog_done": "Analiz tamamlandı!",
        "tech_err_expander": "Teknik hata detayı",
        "unreadable_warn": "Fotoğraftaki 'İçindekiler' yazısı okunamadı. Daha aydınlık bir yerde, yazıya yaklaşıp bulanık olmadan tekrar çek.",
        "metric_score": "Temizlik Skoru",
        "metric_verdict": "Durum",
        "model_caption": "Metin çıkarma modeli: `{model}` | Ayrıştırılan ana bileşen: {count}",
        "clean_success": "Veritabanındaki riskli katkı maddelerinden hiçbiri tespit edilmedi.",
        "findings_header": "Tespit Edilen Maddeler ({count})",
        "risk_high": "Yüksek",
        "risk_medium": "Orta",
        "risk_low": "Düşük",
        "risk_info": "Bilgi (Endüstriyel)",
        "risk_default": "Bilgi",
        "penalty_pts": "**-{penalty} puan**",
        "penalty_zero": "**Puan kırılmadı**",
        "lbl_pos": "Konum",
        "lbl_match": "Eşleşen ifade",
        "lbl_conf": "Benzerlik: %{conf}",
        "expander_raw": "Modelin Okuduğu Ham Metin ve Sıra Ayrıştırması",
        "raw_ocr_title": "**Ham OCR Çıktısı:**",
        "top_items_title": "**Sıralı Ana Bileşenler (Ağırlıkça Çoktan Aza):**",
        "ocr_prompt": (
            "Bu fotoğraftaki gıda ürününün 'İçindekiler' listesini virgülle ayrılmış düz metin olarak döndür. "
            "Pakette Türkçe 'İçindekiler' varsa SADECE Türkçe kısmı al; Türkçe yoksa İngilizce 'Ingredients' "
            "kısmını al. Diğer dilleri (Arapça, Fransızca, Almanca vb.) tamamen atla ve kesinlikle çeviri yapma. "
            "Ürün adını, dil kodunu (/TR/, /EN/) ve 'İçindekiler:'/'Ingredients:' başlığını yazma, sadece bileşenleri "
            "listele. Bariz OCR harf hatalarını düzelt, pakette olmayan hiçbir şeyi ekleme. Okunamıyorsa sadece 'UNREADABLE' yaz."
        ),
    },
    "en": {
        "title": "Grocery Ingredient Scanner",
        "subtitle": "Hybrid Architecture v2: Vision OCR + Position-Weighted Additive Engine",
        "api_key_missing": "GEMINI_API_KEY was not found in .env or Streamlit secrets.",
        "err_empty": "The uploaded file is empty (0 KB). Please select the photo again.",
        "err_too_large": "Photo is too large ({size_mb:.1f} MB). Maximum supported size is {max_mb} MB. Try uploading a screenshot of the label.",
        "err_unidentified": "Could not read '{name}' as an image. The format may be unsupported or corrupted; try uploading a screenshot instead.",
        "err_unexpected": "Unexpected error while opening the photo ({err_type}).",
        "api_429": "Daily free quota appears to be reached. Please try again in a few minutes.",
        "api_503": "The AI server is currently overloaded. Wait 10–15 seconds and try again.",
        "api_timeout": "The request timed out. Your connection may be slow—please try again.",
        "api_network": "Network connection failed. Check your internet and try again.",
        "api_generic": "Could not get a response from the AI models. Please try again in a moment.",
        "input_mode_label": "Photo input method",
        "mode_upload": "Upload from Gallery",
        "mode_camera": "Take Photo",
        "uploader_label": "Select a clear photo of the 'Ingredients' label",
        "uploader_tip": "Tip: If the file name doesn't appear below after selecting, your mobile browser reloaded—try picking it again or use 'Take Photo' above.",
        "camera_label": "Focus clearly on the ingredients text and capture",
        "camera_tip": "Tip: For very small text, shoot with your regular camera app and upload it via 'Upload from Gallery'.",
        "load_failed": "Failed to load photo: {error}",
        "photo_ready": "Photo loaded ({size_mb:.1f} MB) — Ready to analyze.",
        "analyze_btn": "Analyze Ingredients",
        "view_photo": "View uploaded photo",
        "prog_prep": "Preparing photo for AI...",
        "prog_ocr_first": "Reading the ingredients label (3–5 sec)...",
        "prog_ocr_retry": "Primary model didn't respond, trying fallback ({idx}/{total})...",
        "prog_calc": "Checking additives and calculating score...",
        "prog_done": "Analysis complete!",
        "tech_err_expander": "Technical error details",
        "unreadable_warn": "Could not read the 'Ingredients' text in the photo. Retake it in better lighting, closer to the label, and in focus.",
        "metric_score": "Cleanliness Score",
        "metric_verdict": "Verdict",
        "model_caption": "OCR model: `{model}` | Parsed top-level ingredients: {count}",
        "clean_success": "None of the risky additives in our database were detected.",
        "findings_header": "Detected Substances ({count})",
        "risk_high": "High",
        "risk_medium": "Medium",
        "risk_low": "Low",
        "risk_info": "Info (Industrial)",
        "risk_default": "Info",
        "penalty_pts": "**-{penalty} pts**",
        "penalty_zero": "**No penalty**",
        "lbl_pos": "Position",
        "lbl_match": "Matched text",
        "lbl_conf": "Match: {conf}%",
        "expander_raw": "Raw OCR Output & Ingredient Order",
        "raw_ocr_title": "**Raw OCR Output:**",
        "top_items_title": "**Ordered Main Ingredients (Highest to Lowest by Weight):**",
        "ocr_prompt": (
            "Extract the food product's ingredients list from this photo as plain comma-separated text. "
            "If an English 'Ingredients' section exists, extract ONLY the English one; if there is no English section, "
            "extract the Turkish 'İçindekiler' section instead. Ignore all other languages (Arabic, French, German, etc.) "
            "and do NOT translate. Omit product names, language tags (/EN/, /TR/), and the 'Ingredients:' header—list only "
            "the ingredients. Fix obvious OCR typos without adding anything missing from the package. "
            "If unreadable, return only 'UNREADABLE'."
        ),
    },
}

st.set_page_config(page_title="İçerik Tarayıcısı | Ingredient Scanner", layout="centered")

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #1e1132 0%, #3b2060 50%, #191838 100%);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

_, lang_col = st.columns([4, 1])
with lang_col:
    lang = st.radio(
        "Language",
        options=["tr", "en"],
        format_func=lambda x: "TR" if x == "tr" else "EN",
        horizontal=True,
        label_visibility="collapsed",
        key="app_lang",
    )

t = TEXTS[lang]

st.title(t["title"])
st.caption(t["subtitle"])

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error(t["api_key_missing"])
    st.stop()

client = genai.Client(api_key=api_key)


def load_and_validate_image(file_obj, texts: dict) -> tuple[Image.Image | None, str | None, float]:
    """Yüklenen dosyayı doğrular; (Image, hata_mesajı, boyut_mb) döndürür."""
    size_bytes = getattr(file_obj, "size", 0) or 0
    size_mb = size_bytes / (1024 * 1024)

    if size_bytes == 0:
        return None, texts["err_empty"], 0.0

    if size_mb > MAX_FILE_MB:
        return (
            None,
            texts["err_too_large"].format(size_mb=size_mb, max_mb=MAX_FILE_MB),
            size_mb,
        )

    try:
        file_obj.seek(0)
        img = Image.open(file_obj)
        img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((1280, 1280))
        return img, None, size_mb
    except UnidentifiedImageError:
        return None, texts["err_unidentified"].format(name=file_obj.name), size_mb
    except Exception as e:
        return None, texts["err_unexpected"].format(err_type=type(e).__name__), size_mb


def format_api_error(raw_err: str, texts: dict) -> str:
    """Teknik API hatalarını seçilen dilde anlaşılır açıklamaya çevirir."""
    low = raw_err.lower()
    if "429" in low or "quota" in low or "resource_exhausted" in low:
        return texts["api_429"]
    if "503" in low or "unavailable" in low or "overloaded" in low:
        return texts["api_503"]
    if "zaman aşımı" in low or "timeout" in low:
        return texts["api_timeout"]
    if "connection" in low or "network" in low:
        return texts["api_network"]
    return texts["api_generic"]


def extract_ingredients(prompt_text: str, img: Image.Image, on_attempt=None) -> tuple[str, str]:
    errors = []
    total = len(MODEL_CANDIDATES)
    for idx, model_name in enumerate(MODEL_CANDIDATES, start=1):
        if on_attempt:
            on_attempt(idx, total, model_name)

        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(
                client.models.generate_content,
                model=model_name,
                contents=[prompt_text, img],
            )
            response = future.result(timeout=15)
            text = (response.text or "").strip()
            if text:
                return text, model_name
            errors.append(f"{model_name}: empty response")
        except TimeoutError:
            errors.append(f"{model_name}: timeout")
        except Exception as e:
            errors.append(f"{model_name}: {e}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    raise RuntimeError(" | ".join(errors))


input_mode = st.radio(
    t["input_mode_label"],
    options=["upload", "camera"],
    format_func=lambda x: t[f"mode_{x}"],
    horizontal=True,
    label_visibility="collapsed",
)

active_file = None
if input_mode == "upload":
    active_file = st.file_uploader(
        t["uploader_label"],
        type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
        key="paket_yukleyici",
    )
    if active_file is None:
        st.caption(t["uploader_tip"])
else:
    active_file = st.camera_input(
        t["camera_label"],
        key="paket_kamerasi",
    )
    if active_file is None:
        st.caption(t["camera_tip"])


if active_file is not None:
    image, error_msg, size_mb = load_and_validate_image(active_file, t)

    if error_msg:
        st.error(t["load_failed"].format(error=error_msg))
        st.stop()

    st.success(t["photo_ready"].format(size_mb=size_mb))
    analyze_clicked = st.button(t["analyze_btn"], type="primary", use_container_width=True)

    with st.expander(t["view_photo"], expanded=False):
        st.image(image, width=300)

    if analyze_clicked:
        progress_bar = st.progress(15, text=t["prog_prep"])

        def update_ocr_progress(idx: int, total: int, _model_name: str):
            pct = min(30 + int((idx - 1) * (40 / max(total, 1))), 70)
            label = (
                t["prog_ocr_first"]
                if idx == 1
                else t["prog_ocr_retry"].format(idx=idx, total=total)
            )
            progress_bar.progress(pct, text=label)

        try:
            raw_text, used_model = extract_ingredients(
                t["ocr_prompt"], image, on_attempt=update_ocr_progress
            )
        except Exception as e:
            progress_bar.empty()
            st.error(format_api_error(str(e), t))
            with st.expander(t["tech_err_expander"]):
                st.code(str(e))
            st.stop()

        if not raw_text or any(tok in raw_text.upper() for tok in ("OKUNAMADI", "UNREADABLE")):
            progress_bar.empty()
            st.warning(t["unreadable_warn"])
            st.stop()

        progress_bar.progress(85, text=t["prog_calc"])
        result = analyze_ingredients(raw_text, lang=lang)
        progress_bar.progress(100, text=t["prog_done"])

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric(t["metric_score"], f"{result['score']} / 100")
        col2.metric(t["metric_verdict"], result["verdict"])
        st.progress(max(0.0, min(1.0, result["score"] / 100)))
        st.caption(t["model_caption"].format(model=used_model, count=len(result["top_items"])))

        risky_findings = [f for f in result["findings"] if f["penalty"] > 0]
        if not risky_findings:
            st.success(t["clean_success"])

        if result["findings"]:
            st.subheader(t["findings_header"].format(count=len(result["findings"])))
            risk_labels = {
                "high": t["risk_high"],
                "medium": t["risk_medium"],
                "low": t["risk_low"],
                "info": t["risk_info"],
            }
            for item in result["findings"]:
                risk_label = risk_labels.get(item["risk"], t["risk_default"])
                penalty_text = (
                    t["penalty_pts"].format(penalty=item["penalty"])
                    if item["penalty"] > 0
                    else t["penalty_zero"]
                )
                conf_text = t["lbl_conf"].format(conf=item["confidence"])

                msg = (
                    f"**{item['name']}** ({item['category']} — {risk_label} | {penalty_text})\n\n"
                    f"{item['note']}\n\n"
                    f"_{t['lbl_pos']}:_ {item['rank_note']} · _{t['lbl_match']}:_ `{item['matched_text']}` ({conf_text})"
                )
                if item["risk"] == "high":
                    st.error(msg)
                elif item["risk"] == "medium":
                    st.warning(msg)
                else:
                    st.info(msg)

        with st.expander(t["expander_raw"]):
            st.markdown(t["raw_ocr_title"])
            st.write(raw_text)
            st.markdown(t["top_items_title"])
            for idx, part in enumerate(result["top_items"], start=1):
                st.write(f"{idx}. {part}")