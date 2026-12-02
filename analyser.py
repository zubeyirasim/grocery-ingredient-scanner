import json
import re
from pathlib import Path
from rapidfuzz import fuzz

RISK_PENALTY = {
    "high": 25,
    "medium": 15,
    "low": 8,
    "info": 0,
}

NEGATION_WORDS = ("ilavesiz", "içermez", "şekersiz", "yoktur", "katkısız")

# Katkı maddeleriyle yazımı çok benzeyen zararsız bileşenler (örn. askorbik asit vs sorbik asit)
SAFE_EXACT_TOKENS = {
    "askorbik asit",
    "ascorbic acid",
    "sitrik asit",
    "citric acid",
    "laktik asit",
    "malik asit",
    "tartarik asit",
}


def normalize_text(text: str) -> str:
    tr_map = str.maketrans("İIĞÜŞÖÇ", "iığüşöç")
    cleaned = text.translate(tr_map).lower()
    # E 250 veya E-250 gibi yazımları e250 haline getirir
    cleaned = re.sub(r"\be[\s\-]+(\d{3,4}[a-z]?)\b", r"e\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def split_top_level(text: str) -> list[str]:
    """Parantez içindeki virgülleri ve %7,3 gibi ondalıkları bölmeden ana maddeleri ayırır."""
    items = []
    current = []
    depth = 0

    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
            current.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch in ",;\n" and depth == 0:
            if ch == "," and i > 0 and i + 1 < len(text) and text[i - 1].isdigit() and text[i + 1].isdigit():
                current.append(ch)
            else:
                part = "".join(current).strip()
                if part:
                    items.append(part)
                current = []
        else:
            current.append(ch)

    tail = "".join(current).strip()
    if tail:
        items.append(tail)

    return items


def extract_subtokens(item_text: str) -> list[str]:
    """Bir ana maddenin kendisini ve parantez/virgül içi alt bileşenlerini çıkarır."""
    norm_full = normalize_text(item_text)
    parts = re.split(r"[\(\)\[\],;/]+", norm_full)
    tokens = [p.strip(" .:-") for p in parts if p.strip(" .:-")]
    if norm_full not in tokens:
        tokens.insert(0, norm_full)
    return tokens


def get_position_multiplier(rank: int) -> tuple[float, str]:
    if rank <= 3:
        return 1.5, f"{rank}. sıra (ilk 3 - yüksek oran, 1.5x etki)"
    if rank <= 6:
        return 1.2, f"{rank}. sıra (üst sıralar, 1.2x etki)"
    return 1.0, f"{rank}. sıra (standart etki)"


def load_additives(path: str = "additives.json") -> list[dict]:
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def is_excluded(token: str, alias: str) -> bool:
    # Bilinen zararsız bileşenleri (örn. C vitamini = askorbik asit) doğrudan koru
    if token in SAFE_EXACT_TOKENS:
        return True
    if "askorbik" in token and "sorbik" in alias:
        return True

    # "doğal aroma verici" masumdur; "doğala özdeş aroma" sentetiktir
    if "aroma" in alias and "doğal" in token and "doğala özdeş" not in token:
        return True

    # "şeker ilavesiz", "koruyucu içermez" gibi ifadelerde yanlış alarmı engelle
    if any(neg in token for neg in NEGATION_WORDS):
        if alias in ("şeker", "sugar", "koruyucu") or "şeker" in alias:
            return True

    return False


def analyze_ingredients(raw_text: str, db_path: str = "additives.json") -> dict:
    additives = load_additives(db_path)
    cleaned_raw = re.sub(r"^(içindekiler|ingredients)\s*:\s*", "", raw_text.strip(), flags=re.IGNORECASE)

    top_items = split_top_level(cleaned_raw)
    indexed_items = [(idx + 1, item, extract_subtokens(item)) for idx, item in enumerate(top_items)]

    findings = []
    seen_names = set()

    for additive in additives:
        best_match = None  # (confidence, rank, matched_token)
        matched_tokens = []

        for alias in additive["aliases"]:
            norm_alias = normalize_text(alias)
            use_word_boundary = len(norm_alias) <= 6
            alias_best = None

            for rank, _, subtokens in indexed_items:
                for token in subtokens:
                    if is_excluded(token, norm_alias):
                        continue

                    score_candidate = 0
                    if use_word_boundary:
                        if re.search(rf"\b{re.escape(norm_alias)}\b", token):
                            score_candidate = 100
                    else:
                        if norm_alias in token:
                            score_candidate = 100
                        elif len(token) >= 5:
                            ratio = int(fuzz.ratio(norm_alias, token))
                            if ratio >= 84:
                                score_candidate = ratio

                    if score_candidate > 0:
                        if (
                            alias_best is None
                            or score_candidate > alias_best[0]
                            or (score_candidate == alias_best[0] and rank < alias_best[1])
                            or (
                                score_candidate == alias_best[0]
                                and rank == alias_best[1]
                                and len(token) < len(alias_best[2])
                            )
                        ):
                            alias_best = (score_candidate, rank, token)

            if alias_best:
                if alias_best[2] not in matched_tokens:
                    matched_tokens.append(alias_best[2])
                if (
                    best_match is None
                    or alias_best[0] > best_match[0]
                    or (alias_best[0] == best_match[0] and alias_best[1] < best_match[1])
                ):
                    best_match = alias_best

        if best_match and additive["name"] not in seen_names:
            confidence, rank, _ = best_match
            seen_names.add(additive["name"])
            base_penalty = RISK_PENALTY.get(additive["risk"], 10)
            multiplier, rank_note = get_position_multiplier(rank)
            final_penalty = int(round(base_penalty * multiplier))
            if base_penalty == 0:
                rank_note = f"{rank}. sıra (bilgi amaçlı, puana etkisi yok)"

            findings.append({
                "name": additive["name"],
                "category": additive["category"],
                "risk": additive["risk"],
                "note": additive["note"],
                "matched_text": ", ".join(matched_tokens),
                "confidence": confidence,
                "rank": rank,
                "rank_note": rank_note,
                "penalty": final_penalty,
            })

    findings.sort(key=lambda x: (-x["penalty"], x["rank"]))

    score = max(0, 100 - sum(f["penalty"] for f in findings))

    if score >= 80:
        verdict = "Temiz / Düşük Risk"
    elif score >= 50:
        verdict = "Dikkatli Tüketilmeli"
    else:
        verdict = "Yüksek İşlenmiş / Riskli"

    return {
        "score": score,
        "verdict": verdict,
        "findings": findings,
        "top_items": top_items,
    }