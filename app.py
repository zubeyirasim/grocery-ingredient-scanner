import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import streamlit as st
from PIL import Image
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

st.set_page_config(page_title="İçerik & Katkı Tarayıcısı v2", layout="centered")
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


def extract_ingredients(prompt_text: str, img: Image.Image) -> tuple[str, str]:
    errors = []
    for model_name in MODEL_CANDIDATES:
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
        except TimeoutError:
            errors.append(f"{model_name}: zaman aşımı")
        except Exception as e:
            errors.append(f"{model_name}: {e}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    raise RuntimeError(" | ".join(errors))


uploaded_file = st.file_uploader(
    "Ürünün 'İçindekiler' kısmının net bir fotoğrafını yükle",
    type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
)

if uploaded_file:
    image = Image.open(uploaded_file)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.thumbnail((1280, 1280))

    st.image(image, caption="Yüklenen Paket", use_container_width=True)

    if st.button("İçeriği Analiz Et", type="primary"):
        prompt = (
            "Bu fotoğraftaki gıda ürününün SADECE Türkçe 'İçindekiler' kısmındaki maddeleri "
            "virgülle ayrılmış düz metin olarak döndür. Pakette başka diller (İngilizce, Fransızca, "
            "Arapça vb.) varsa onları tamamen atla. Ürün adını, dil kodunu (/TR/) ve 'İçindekiler:' "
            "başlığını yazma, sadece bileşenleri listele. Bariz Türkçe OCR harf hatalarını düzelt, "
            "pakette olmayan hiçbir şeyi ekleme. Okunamıyorsa sadece 'OKUNAMADI' yaz."
        )

        with st.spinner("Fotoğraftaki içindekiler okunuyor..."):
            try:
                raw_text, used_model = extract_ingredients(prompt, image)
            except Exception as e:
                st.error(f"Hiçbir model yanıt vermedi: {e}")
                st.stop()

        if not raw_text or raw_text == "OKUNAMADI":
            st.warning("İçindekiler kısmı okunamadı. Daha aydınlık ve net bir fotoğraf dene.")
            st.stop()

        result = analyze_ingredients(raw_text)

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("Temizlik Skoru", f"{result['score']} / 100")
        col2.metric("Durum", result["verdict"])
        st.progress(result["score"] / 100)
        st.caption(f"Metin çıkarma modeli: `{used_model}` | Ayrıştırılan ana bileşen: {len(result['top_items'])}")

        if result["findings"]:
            st.subheader(f"Tespit Edilen Maddeler ({len(result['findings'])})")
            for item in result["findings"]:
                risk_label = {"high": "Yüksek", "medium": "Orta", "low": "Düşük"}[item["risk"]]
                msg = (
                    f"**{item['name']}** ({item['category']} — Risk: {risk_label} | **-{item['penalty']} puan**)\n\n"
                    f"{item['note']}\n\n"
                    f"_Konum:_ {item['rank_note']} · _Eşleşen ifade:_ `{item['matched_text']}` (Benzerlik: %{item['confidence']})"
                )
                if item["risk"] == "high":
                    st.error(msg)
                elif item["risk"] == "medium":
                    st.warning(msg)
                else:
                    st.info(msg)
        else:
            st.success("Veritabanındaki riskli katkı maddelerinden hiçbiri tespit edilmedi.")

        with st.expander("Modelin Okuduğu Ham Metin ve Sıra Ayrıştırması"):
            st.markdown("**Ham OCR Çıktısı:**")
            st.write(raw_text)
            st.markdown("**Sıralı Ana Bileşenler (Ağırlıkça Çoktan Aza):**")
            for idx, part in enumerate(result["top_items"], start=1):
                st.write(f"{idx}. {part}")