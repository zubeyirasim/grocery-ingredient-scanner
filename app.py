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

st.set_page_config(page_title="İçerik & Katkı Tarayıcısı v2", layout="centered")
st.set_page_config(page_title="İçerik & Katkı Tarayıcısı v2", layout="centered")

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
st.title("Market Ürünü İçerik Tarayıcısı")
st.caption("Hibrit Mimari v2: Vision OCR + Sıra Ağırlıklı Katkı Analiz Motoru")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error(".env dosyasında GEMINI_API_KEY bulunamadı. Lütfen anahtarını ekle.")
    st.stop()

client = genai.Client(api_key=api_key)


def load_and_validate_image(file_obj) -> tuple[Image.Image | None, str | None, float]:
    """Yüklenen dosyayı doğrular; (Image, hata_mesajı, boyut_mb) döndürür."""
    size_bytes = getattr(file_obj, "size", 0) or 0
    size_mb = size_bytes / (1024 * 1024)

    if size_bytes == 0:
        return None, "Dosya boş geldi (0 KB). Fotoğraf tam aktarılamadı, tekrar seçmeyi dene.", 0.0

    if size_mb > MAX_FILE_MB:
        return (
            None,
            f"Fotoğraf çok büyük ({size_mb:.1f} MB). En fazla {MAX_FILE_MB} MB destekleniyor. "
            "Fotoğrafın ekran görüntüsünü alıp yükleyebilirsin.",
            size_mb,
        )

    try:
        file_obj.seek(0)
        img = Image.open(file_obj)
        img.load()  # Dosyanın yarım inmiş veya bozuk olup olmadığını burada yakalar
        img = ImageOps.exif_transpose(img)  # Telefonların yan/ters çektiği fotoğrafları düzeltir
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((1280, 1280))
        return img, None, size_mb
    except UnidentifiedImageError:
        return (
            None,
            f"'{file_obj.name}' dosyası fotoğraf olarak okunamadı. Desteklenmeyen veya bozuk bir "
            "format olabilir; fotoğrafın ekran görüntüsünü alıp yüklemeyi dene.",
            size_mb,
        )
    except Exception as e:
        return None, f"Fotoğraf açılırken beklenmeyen bir sorun çıktı ({type(e).__name__}).", size_mb


def format_api_error(raw_err: str) -> str:
    """Teknik API hatalarını kullanıcının anlayacağı Türkçe açıklamaya çevirir."""
    low = raw_err.lower()
    if "429" in low or "quota" in low or "resource_exhausted" in low:
        return "Günlük ücretsiz okuma kotası dolmuş görünüyor. Birkaç dakika sonra tekrar dene."
    if "503" in low or "unavailable" in low or "overloaded" in low:
        return "Yapay zeka sunucusu şu an çok yoğun. 10–15 saniye bekleyip tekrar dene."
    if "zaman aşımı" in low or "timeout" in low:
        return "Sunucu zaman aşımına uğradı. İnternet bağlantın zayıf olabilir, tekrar dene."
    if "connection" in low or "network" in low:
        return "İnternet bağlantısı koptu. Bağlantıyı kontrol edip tekrar dene."
    return "Yapay zeka modellerinden yanıt alınamadı. Birkaç saniye sonra tekrar dene."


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
            errors.append(f"{model_name}: boş yanıt")
        except TimeoutError:
            errors.append(f"{model_name}: zaman aşımı")
        except Exception as e:
            errors.append(f"{model_name}: {e}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    raise RuntimeError(" | ".join(errors))


input_mode = st.radio(
    "Fotoğraf yükleme yöntemi",
    ["Galeriden Yükle", "Kamerayla Çek"],
    horizontal=True,
    label_visibility="collapsed",
)

active_file = None
if input_mode == "Galeriden Yükle":
    active_file = st.file_uploader(
        "Ürünün 'İçindekiler' kısmının net bir fotoğrafını seç",
        type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
        key="paket_yukleyici",
    )
    if active_file is None:
        st.caption(
            "İpucu: Seçim sonrası aşağıda dosya adı görünmüyorsa telefonun tarayıcıyı yenilemiş demektir; "
            "bir kez daha seçebilir veya üstten 'Kamerayla Çek' seçeneğini kullanabilirsin."
        )
else:
    active_file = st.camera_input(
        "İçindekiler yazısını netleştirip çek",
        key="paket_kamerasi",
    )
    if active_file is None:
        st.caption("İpucu: Çok küçük yazılarda odaklanmazsa normal kamerayla çekip 'Galeriden Yükle'den seçebilirsin.")


if active_file is not None:
    image, error_msg, size_mb = load_and_validate_image(active_file)

    if error_msg:
        st.error(f"Fotoğraf yüklenemedi: {error_msg}")
        st.stop()

    st.success(f"Fotoğraf yüklendi ({size_mb:.1f} MB) — Analize hazır.")
    analyze_clicked = st.button("İçeriği Analiz Et", type="primary", use_container_width=True)

    with st.expander("Yüklenen fotoğrafı gör", expanded=False):
        st.image(image, width=300)

    if analyze_clicked:
        progress_bar = st.progress(15, text="Fotoğraf yapay zekaya hazırlanıyor...")

        prompt = (
            "Bu fotoğraftaki gıda ürününün SADECE Türkçe 'İçindekiler' kısmındaki maddeleri "
            "virgülle ayrılmış düz metin olarak döndür. Pakette başka diller (İngilizce, Fransızca, "
            "Arapça vb.) varsa onları tamamen atla. Ürün adını, dil kodunu (/TR/) ve 'İçindekiler:' "
            "başlığını yazma, sadece bileşenleri listele. Bariz Türkçe OCR harf hatalarını düzelt, "
            "pakette olmayan hiçbir şeyi ekleme. Okunamıyorsa sadece 'OKUNAMADI' yaz."
        )

        def update_ocr_progress(idx: int, total: int, _model_name: str):
            pct = min(30 + int((idx - 1) * (40 / max(total, 1))), 70)
            label = (
                "Yapay zeka içindekiler yazısını okuyor (3–5 sn)..."
                if idx == 1
                else f"İlk model yanıt vermedi, yedek model deneniyor ({idx}/{total})..."
            )
            progress_bar.progress(pct, text=label)

        try:
            raw_text, used_model = extract_ingredients(prompt, image, on_attempt=update_ocr_progress)
        except Exception as e:
            progress_bar.empty()
            st.error(format_api_error(str(e)))
            with st.expander("Teknik hata detayı"):
                st.code(str(e))
            st.stop()

        if not raw_text or "OKUNAMADI" in raw_text.upper():
            progress_bar.empty()
            st.warning(
                "Fotoğraftaki 'İçindekiler' yazısı okunamadı. "
                "Daha aydınlık bir yerde, yazıya yaklaşıp bulanık olmadan tekrar çek."
            )
            st.stop()

        progress_bar.progress(85, text="Katkı maddeleri ve risk skoru hesaplanıyor...")
        result = analyze_ingredients(raw_text)
        progress_bar.progress(100, text="Analiz tamamlandı!")

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("Temizlik Skoru", f"{result['score']} / 100")
        col2.metric("Durum", result["verdict"])
        st.progress(max(0.0, min(1.0, result["score"] / 100)))
        st.caption(f"Metin çıkarma modeli: `{used_model}` | Ayrıştırılan ana bileşen: {len(result['top_items'])}")

        risky_findings = [f for f in result["findings"] if f["penalty"] > 0]
        if not risky_findings:
            st.success("Veritabanındaki riskli katkı maddelerinden hiçbiri tespit edilmedi.")

        if result["findings"]:
            st.subheader(f"Tespit Edilen Maddeler ({len(result['findings'])})")
            for item in result["findings"]:
                risk_label = {
                    "high": "Yüksek",
                    "medium": "Orta",
                    "low": "Düşük",
                    "info": "Bilgi (Endüstriyel)",
                }.get(item["risk"], "Bilgi")

                penalty_text = (
                    f"**-{item['penalty']} puan**"
                    if item["penalty"] > 0
                    else "**Puan kırılmadı**"
                )

                msg = (
                    f"**{item['name']}** ({item['category']} — {risk_label} | {penalty_text})\n\n"
                    f"{item['note']}\n\n"
                    f"_Konum:_ {item['rank_note']} · _Eşleşen ifade:_ `{item['matched_text']}` (Benzerlik: %{item['confidence']})"
                )
                if item["risk"] == "high":
                    st.error(msg)
                elif item["risk"] == "medium":
                    st.warning(msg)
                else:
                    st.info(msg)

        with st.expander("Modelin Okuduğu Ham Metin ve Sıra Ayrıştırması"):
            st.markdown("**Ham OCR Çıktısı:**")
            st.write(raw_text)
            st.markdown("**Sıralı Ana Bileşenler (Ağırlıkça Çoktan Aza):**")
            for idx, part in enumerate(result["top_items"], start=1):
                st.write(f"{idx}. {part}")