import sys
import asyncio
import edge_tts
import re
import math
import ollama
import os
import json
import logging
import requests
from typing import Optional
from weather import OpenMeteoClient, WeatherResult
import feedparser
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from collections import Counter
from xml.sax.saxutils import escape
import voix_perso
from babel.dates import format_date

now = datetime.now()
date = format_date(now, format='EEEE d MMMM yyyy', locale='fr_FR').capitalize()
if now.minute >= 20:
    now = now + timedelta(hours=1)
hour = now.strftime("%Hh")

# ---------------------------
# 🪵 Logging
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

# ---------------------------
# ⚙️ Config
# ---------------------------
MODEL = os.getenv("RADIO_MODEL", "gemma4:latest")
# Durée pendant laquelle Ollama garde le modèle en mémoire après un appel.
# "0" = déchargement immédiat (génération à la demande). Ex : "5m" pour enchaîner.
KEEP_ALIVE = os.getenv("RADIO_KEEP_ALIVE", "0")
# Fenêtre de contexte : doit contenir les dépêches ET la réponse
NUM_CTX = 16384
MAX_SUMMARY_CHARS = 1500
HTTP_TIMEOUT = 15
MAX_RETRIES = 3
# Voix anglophone multilingue : elle parle français et dit les anglicismes et les sigles nativement
VOICE = "en-US-BrianMultilingualNeural"
# Débit de la voix par rapport à sa vitesse naturelle (« +5% » = 5 % plus vite, « -5% » = plus lent)
VOICE_RATE = "+10%"
# Des textes courts, pour que la synthèse se répartisse entre les requêtes
# (et bien sous les 4096 octets au-delà desquels edge-tts coupe en pleine phrase)
TTS_MAX_BYTES = 900
# Requêtes simultanées au service de voix, et essais par texte
TTS_PARALLEL = 6
TTS_ATTEMPTS = 3
# L'audio d'edge-tts est un MP3 à débit constant : sa durée se déduit de sa taille
TTS_BYTES_PER_SECOND = 48_000 // 8
# Silence ajouté entre deux sujets du flash, en secondes
TOPIC_PAUSE_SECONDS = 0.5
# Une trame MP3 muette au format d'edge-tts (24 kHz, 48 kbit/s, mono) : 144 octets pour 24 ms
SILENT_FRAME = b"\xff\xf3\x64\xc4" + bytes(140)

# Seuil en km/h à partir duquel le vent est mentionné
WIND_THRESHOLD_KMH = 50
# Nombre de jours de titres conservés
HISTORY_DAYS = 3
# Formats qui ne sont pas des dépêches : lus tels quels, ils trompent le modèle
SKIPPED_PREFIXES = ("podcast", "vrai ou faux", "infographie", "quiz", "les informés",
                    "météo france 2", "météo france 3")
# Contenus commerciaux (partenariats, bons plans, codes promo) : jamais lus à l'antenne
AD_PATTERN = re.compile(
    r"contenu (?:sponsoris|partenaire|commercial)|partenariat commercial|publi-?reportage|article sponsoris|"
    r"\bsponsoris|\bbons? plans?\b|code promo|codes promo|\bsoldes?\b|\bpromo(?:tion)?s?\b|"
    r"meilleures? offres?|comparateur|\bpub\b|\bpublicit|affili|/sponsor|/partenaire|/bons?-plans?|/shopping",
    re.IGNORECASE)
# Rubriques, dans l'ordre du flash : phrase dite en y entrant, et ce qu'elle couvre (pour le classement)
CATEGORIES = {
    "INTERNATIONAL": ("À l'international.", "actualité et diplomatie hors d'Europe, guerres et conflits, Ukraine comprise"),
    "EUROPE": ("En Europe.", "Union européenne et pays d'Europe, hors France"),
    "POLITIQUE": ("Côté politique.", "gouvernement, Parlement, partis, élections en France"),
    "ECONOMIE": ("Passons à l'économie.", "entreprises, emploi, prix, impôts, budget des ménages"),
    "SOCIETE": ("Côté société.", "justice, faits divers, éducation, logement, vie quotidienne en France"),
    "SANTE": ("La santé.", "médecine, maladies, hôpital"),
    "ENVIRONNEMENT": ("L'environnement.", "climat, pollution, nature, animaux, énergie"),
    "SCIENCES": ("Du côté des sciences.", "recherche, découvertes, espace"),
    "NUMERIQUE": ("Côté numérique.", "informatique, logiciels, internet, appareils électroniques, cybersécurité"),
    "CULTURE": ("La culture.", "cinéma, musique, livres, spectacles, jeux vidéo"),
    "SPORTS": ("Les sports.", "compétitions et sportifs"),
}
SIMILARITY_THRESHOLD = 0.6
# Au-delà, deux dépêches d'un même flash parlent du même sujet (vocabulaire du titre et du résumé)
SUBJECT_THRESHOLD = 0.25
HISTORY_FILE = os.path.join(os.path.dirname(__file__), ".news_history.json")

# ---------------------------
# 📋 History persistence
# ---------------------------
def load_history() -> tuple[list[str], list[str]]:
    """
    Retourne (titres_anciens, titres_du_jour).
    titres_anciens : hier ou avant → utilisés pour filtre de similarité
    titres_du_jour : aujourd'hui → utilisés uniquement pour filtre de doublon exact
    """
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return [], []
        old, today_titles = [], []
        for entry in data:
            if isinstance(entry, dict):
                if entry.get("date", "1970-01-01") < today:
                    old.append(entry["title"])
                else:
                    today_titles.append(entry["title"])
            else:
                old.append(entry)  # anciens formats → traités comme anciens
        return old, today_titles
    except (FileNotFoundError, json.JSONDecodeError):
        return [], []

def save_history(titles: list[str]) -> None:
    """Ajoute les titres diffusés et oublie ceux de plus de HISTORY_DAYS jours."""
    today = datetime.now().strftime("%Y-%m-%d")
    oldest = (datetime.now() - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if not isinstance(existing, list):
            existing = []
    except (FileNotFoundError, json.JSONDecodeError):
        existing = []

    # Les anciens formats (simples chaînes) sont abandonnés au bout du délai
    entries = [e for e in existing if isinstance(e, dict) and e.get("date", "") >= oldest]
    known = {e.get("title") for e in entries}
    for title in titles:
        if title not in known:
            entries.append({"title": title, "date": today})
            known.add(title)

    tmp_path = HISTORY_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, HISTORY_FILE)

# ---------------------------
# FETCH RSS
# ---------------------------
def clean_html(text):
    """Supprime les balises HTML pour un texte propre"""
    return re.sub('<.*?>', '', text)

def normalize_title(title: str) -> str:
    return re.sub(r'\s+', ' ', title.strip().lower())

def is_similar(a: str, b: str) -> bool:
    """Calcule le ratio de similarité entre deux chaînes."""
    matcher = SequenceMatcher(None, a.lower(), b.lower())
    # quick_ratio majore ratio et coûte bien moins : il écarte la plupart des paires
    return matcher.quick_ratio() > SIMILARITY_THRESHOLD and matcher.ratio() > SIMILARITY_THRESHOLD

def subject_vectors(articles: list[dict]) -> list[dict[str, float]]:
    """Un vecteur TF-IDF par dépêche : les mots rares parmi les dépêches du jour pèsent le plus."""
    # Mots d'au moins 4 lettres, coupés à 6 pour réunir pluriels et accords ; le titre compte double
    counts = [Counter(word[:6] for word in re.findall(r"\w{4,}", f"{a['title']} {a['title']} {a['summary']}".lower()))
              for a in articles]
    spread = Counter(word for words in counts for word in words)
    vectors = []
    for words in counts:
        vector = {w: (1 + math.log(n)) * math.log(len(counts) / spread[w]) for w, n in words.items()}
        norm = math.sqrt(sum(x * x for x in vector.values())) or 1
        vectors.append({w: x / norm for w, x in vector.items()})
    return vectors

def subject_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(x * b.get(w, 0) for w, x in a.items())

def select_top_news(articles: list[dict], top_k: int = 6, history: Optional[list[str]] = None,
                    today_titles: Optional[list[str]] = None):
    history = history or []
    # Aujourd'hui : on n'écarte que les titres identiques, pour laisser passer les suites d'une actualité
    already_aired = {normalize_title(t) for t in today_titles or []}

    # 1. Filtrage similarité contre l'historique
    filtered_articles = []
    for art in articles:
        title_to_check = art['title']
        is_duplicate = normalize_title(title_to_check) in already_aired
        if is_duplicate:
            log.info(f"Filtre déjà diffusé aujourd'hui : {title_to_check}")

        for past_title in history:
            if is_similar(title_to_check, past_title):
                is_duplicate = True
                log.info(f"Filtre historique : {title_to_check} -> {past_title}")
                break

        if not is_duplicate:
            for accepted in filtered_articles:
                if is_similar(title_to_check, accepted['title']):
                    is_duplicate = True
                    log.info(f"Filtre doublon batch : {title_to_check} -> {accepted['title']}")
                    break

        if not is_duplicate:
            filtered_articles.append(art)

    if not filtered_articles:
        log.warning("Tous les articles filtrés, on repart des originaux.")
        filtered_articles = articles[:]

    # 2. Sélection équilibrée entre les flux : un article de chacun à tour de rôle,
    #    pour que chaque rubrique soit représentée
    per_feed: dict[str, list[dict]] = {}
    for art in filtered_articles:
        per_feed.setdefault(art["source"], []).append(art)

    # Un sujet n'est dit qu'une fois, même si les titres diffèrent : la dépêche suivante prend la place
    vectors = {id(art): vector for art, vector in zip(articles, subject_vectors(articles))}
    selected = []
    for rank in range(max(map(len, per_feed.values()))):
        for feed in per_feed.values():
            if rank >= len(feed) or len(selected) >= top_k:
                continue
            art = feed[rank]
            twin = next((s for s in selected
                         if subject_similarity(vectors[id(art)], vectors[id(s)]) > SUBJECT_THRESHOLD), None)
            if twin:
                log.info(f"Filtre même sujet : {art['title']} -> {twin['title']}")
            else:
                selected.append(art)
        if len(selected) >= top_k:
            break

    log.info(f"Articles sélectionnés : {len(selected)}")
    return selected

def fetch_and_rank_news(rss_urls: list[str], target_news_number: int, max_articles: int = 20):
    all_articles = []

    for url in rss_urls:
        try:
            response = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": "radio-generator/1.0"})
            response.raise_for_status()
        except requests.RequestException as e:
            log.warning(f"Flux inaccessible : {url} ({e})")
            continue
        feed = feedparser.parse(response.content)

        if not feed.entries:
            log.warning(f"Flux vide ou invalide : {url}")
            continue
        
        feed_title = extract_source_name(url)

        for entry in feed.entries[:max_articles]:
            title = entry.get("title", "")
            if title.lower().startswith(SKIPPED_PREFIXES):
                continue

            if "content" in entry:
                summary = entry.content[0].value
            else:
                summary = entry.get("summary", "") or entry.get("description", "")

            if AD_PATTERN.search(" ".join([title, entry.get("link", ""), *(t.get("term", "") for t in entry.get("tags", []))])):
                log.info(f"Filtre publicitaire : {title}")
                continue

            summary = clean_html(summary)[:MAX_SUMMARY_CHARS].strip()
            # Avec le titre seul, le modèle invente le reste
            if not summary:
                log.info(f"Filtre sans résumé : {title}")
                continue

            # Récupérer la date de publication
            published = entry.get("published_parsed") or entry.get("updated_parsed")
            if published:
                pub_dt = datetime(*published[:6])
            else:
                pub_dt = datetime.min  # articles sans date mis en dernier

            all_articles.append({
                "title": title,
                "summary": summary,
                "source": url,
                "source_name": feed_title,
                "published": pub_dt,
            })
    
    if not all_articles:
        raise ValueError("Tous les flux RSS sont vides ou invalides")

    # Dédoublonnage
    seen_titles = set()
    unique_articles = []
    for art in all_articles:
        title_key = normalize_title(art['title'])
        if title_key not in seen_titles:
            seen_titles.add(title_key)
            unique_articles.append(art)
    all_articles = unique_articles

    # Tri du plus récent au plus ancien (plus de shuffle)
    all_articles.sort(key=lambda a: a["published"], reverse=True)
    log.info(f"Article le plus récent : {all_articles[0]['published']} — {all_articles[0]['title']}")

    history, today_titles = load_history()
    if os.getenv("RADIO_REPEAT_TODAY"):   # flash refait : les titres déjà dits aujourd'hui reviennent
        today_titles = []
    top_articles = select_top_news(all_articles, top_k=target_news_number,
                                   history=history, today_titles=today_titles)

    return top_articles

# ---------------------------
# 🔧 LLM utilities
# ---------------------------
class GenerationError(Exception):
    """La génération a échoué : aucun fichier ne doit être produit."""

def call_llm(prompt: str, system_prompt: str, temperature: float = 1.0, max_tokens: int = 1024,
             keep_alive: str = KEEP_ALIVE, repeat_penalty: float = 1.2) -> str:
    """Call Ollama with retry logic. Raises GenerationError if every attempt fails."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=[{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}],
                options={
                    "temperature": temperature,
                    "top_p": 0.95,
                    "repeat_penalty": repeat_penalty,
                    "num_predict": max_tokens,
                    "num_ctx": NUM_CTX,
                },
                keep_alive=keep_alive,
                # La réflexion préalable du modèle allonge beaucoup l'attente pour ces textes courts
                think=False,
            )
            content = response["message"]["content"].strip()
            if not content:
                raise ValueError("Empty response from model")
            return content
        except Exception as e:
            log.warning(f"Attempt {attempt}/{MAX_RETRIES} failed: {e}")

    raise GenerationError("Aucune réponse du modèle après plusieurs tentatives")

def clean_text(text: str) -> str:
    # Supprimer les méta-introductions du LLM
    meta_patterns = [
        r"^Voici un flash info.*?(?=\n\n|\w{10})",
        r"^Voici les informations.*?(?=\n\n)",
        r"^Flash Info\s*[-–]\s*",
    ]
    for pattern in meta_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)

    # Formules d'invitation (restez informés, suivez notre direct…) : jamais lues à l'antenne
    text = re.sub(r"[^.!?\n]*\b(?:restez|rester|suivez|suivre notre|retrouvez|rejoignez)\b[^.!?\n]*"
                  r"\b(?:inform\w*|direct|live|avec nous|en continu|antenne)\b[^.!?\n]*[.!?]?", '', text, flags=re.IGNORECASE)
    # Correspondants et « direct » : jamais évoqués, la phrase entière est retirée
    text = re.sub(r"[^.!?\n]*(?:\bcorrespondant\w*|\ben direct\b|\ble direct\b|\bdirect\s*:)[^.!?\n]*[.!?]?",
                  '', text, flags=re.IGNORECASE)
    text = re.sub(r'#+\s*', '', text)                              # ## titres
    text = re.sub(r'(?m)^\s*\d{1,2}[\).]\s+', '', text)            # 1. 2. 3.
    text = re.sub(r'\*{1,2}(.*?)\*{1,2}', r'\1', text)            # **gras**
    text = re.sub(r'\[.*?\]', '', text)                            # [crochets]
    text = re.sub(r'\(.*?\)', '', text)                            # (parenthèses)
    text = re.sub(r'\xa0', ' ', text)                              # espaces insécables
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ---------------------------
# 🧠 Main pipeline
# ---------------------------

def weather_code_to_text(code):
    mapping = {
        0: "ciel dégagé",
        1: "quasi dégagé",
        2: "partiellement nuageux",
        3: "couvert",
        45: "brouillard",
        48: "brouillard givrant",
        51: "bruine légère",
        53: "bruine",
        55: "bruine dense",
        56: "bruine verglaçante",
        57: "bruine verglaçante",
        61: "pluie légère",
        63: "pluie modérée",
        65: "pluie forte",
        66: "pluie verglaçante",
        67: "pluie verglaçante",
        71: "neige légère",
        73: "neige",
        75: "fortes chutes de neige",
        77: "neige en grains",
        80: "averses",
        81: "averses",
        82: "fortes averses",
        85: "averses de neige",
        86: "fortes averses de neige",
        95: "orage",
        96: "orage avec grêle",
        99: "orage avec forte grêle"
    }
    return mapping.get(code, "conditions variables")

def anounce_weather(weather: WeatherResult):
    system_prompt = (
        "Tu es un présentateur météo radio.\n"
        "Tu fais un bulletin naturel, fluide et précis.\n"
        "N'INVENTE RIEN.\n"
        "Maximum 3 phrases.\n"
        "Pas d'emoji."
    )

    current = weather.current
    today = weather.forecast[0]

    conditions = weather_code_to_text(today.weathercode)

    wind_line = ""
    if current.windspeed >= WIND_THRESHOLD_KMH:
        wind_line = f"Vent fort : {round(current.windspeed)} km/h.\n"

    prompt = (
        f"Nous sommes le {date}. Il est {hour}\n"
        f"Météo à {weather.city} aujourd'hui.\n"
        f"Actuellement : {round(current.temperature)}°C.\n"
        f"{wind_line}"
        f"Prévisions : min {round(today.temp_min)}°C, max {round(today.temp_max)}°C.\n"
        f"Précipitations prévues : {today.precipitation_sum} mm.\n"
        f"Conditions : {conditions}."
    )

    return call_llm(prompt, system_prompt, temperature=0.2)

def anounce_weather_tomorrow(weather: WeatherResult):
    system_prompt = (
        "Tu es un présentateur météo radio.\n"
        "Tu fais un bulletin fluide et naturel.\n"
        "N'INVENTE RIEN.\n"
        "Maximum 3 phrases.\n"
        "Pas d'emoji."
    )

    tomorrow = weather.forecast[1]

    conditions = weather_code_to_text(tomorrow.weathercode)

    wind_line = ""
    if tomorrow.wind_speed_max >= WIND_THRESHOLD_KMH:
        wind_line = f"Vent fort attendu : jusqu'à {round(tomorrow.wind_speed_max)} km/h.\n"

    prompt = (
        f"Nous sommes le {date}. Il est {hour}\n"
        f"Météo pour demain à {weather.city}.\n"
        f"Températures : min {round(tomorrow.temp_min)}°C, max {round(tomorrow.temp_max)}°C.\n"
        f"Pluie prévue : {tomorrow.precipitation_sum} mm.\n"
        f"{wind_line}"
        f"Conditions : {conditions}."
    )

    return call_llm(prompt, system_prompt, temperature=0.2)


def anounce_weather_week(weather: WeatherResult):
    system_prompt = (
        "Tu es un présentateur météo radio.\n"
        "Tu fais un bulletin fluide et naturel des prochains jours.\n"
        "N'INVENTE RIEN.\n"
        "Synthétise les jours qui se ressemblent.\n"
        "Pas d'emoji."
    )

    days = []
    for day in weather.forecast[1:6]:
        wind = ""
        if day.wind_speed_max >= WIND_THRESHOLD_KMH:
            wind = f", vent fort jusqu'à {round(day.wind_speed_max)} km/h"
        jour = format_date(day.date, format='EEEE d MMMM', locale='fr_FR')
        days.append(
            f"{jour} : min {round(day.temp_min)}°C, max {round(day.temp_max)}°C, "
            f"{weather_code_to_text(day.weathercode)}, {day.precipitation_sum} mm de pluie{wind}."
        )

    prompt = (
        f"Nous sommes le {date}. Il est {hour}\n"
        f"Météo à {weather.city} pour les prochains jours :\n" + "\n".join(days)
    )

    return call_llm(prompt, system_prompt, temperature=0.2)


def format_day(day: dict) -> str:
    return format_date(datetime.strptime(day["date"], "%Y-%m-%d"), format='EEEE d MMMM', locale='fr_FR').capitalize()

# Pour chaque ciel : la phrase dite avant les villes, et le nom employé dans la tendance
SKY_PHRASES = {
    "ciel dégagé": ("le soleil brillera", "du soleil"),
    "quasi dégagé": ("le soleil dominera", "du soleil"),
    "partiellement nuageux": ("soleil et nuages se partageront le ciel", "des éclaircies"),
    "couvert": ("le ciel restera gris", "un ciel gris"),
    "brouillard": ("le brouillard sera au rendez-vous", "du brouillard"),
    "brouillard givrant": ("attention au brouillard givrant", "du brouillard givrant"),
    "bruine légère": ("une petite bruine est attendue", "un peu de bruine"),
    "bruine": ("il faudra compter avec la bruine", "de la bruine"),
    "bruine dense": ("une bruine épaisse est attendue", "une bruine épaisse"),
    "bruine verglaçante": ("méfiez-vous de la bruine verglaçante", "de la bruine verglaçante"),
    "pluie légère": ("quelques petites pluies sont prévues", "des pluies faibles"),
    "pluie modérée": ("la pluie s'invite", "de la pluie"),
    "pluie forte": ("de fortes pluies sont attendues", "de fortes pluies"),
    "pluie verglaçante": ("méfiez-vous de la pluie verglaçante", "de la pluie verglaçante"),
    "neige légère": ("quelques flocons sont attendus", "quelques flocons"),
    "neige": ("la neige s'invite", "de la neige"),
    "fortes chutes de neige": ("de fortes chutes de neige sont attendues", "de fortes chutes de neige"),
    "neige en grains": ("de la neige en grains est attendue", "de la neige en grains"),
    "averses": ("des averses sont à prévoir", "des averses"),
    "fortes averses": ("de fortes averses sont à prévoir", "de fortes averses"),
    "averses de neige": ("des averses de neige sont à prévoir", "des averses de neige"),
    "fortes averses de neige": ("de fortes averses de neige sont à prévoir", "de fortes averses de neige"),
    "orage": ("des orages sont à prévoir", "des orages"),
    "orage avec grêle": ("des orages de grêle sont à prévoir", "des orages de grêle"),
    "orage avec forte grêle": ("de violents orages de grêle sont à prévoir", "de violents orages de grêle"),
    "conditions variables": ("le temps sera changeant", "un temps changeant"),
}

def say_number(value: float) -> str:
    text = f"{abs(value):g}".replace(".", ",")
    return f"moins {text}" if value < 0 else text

def say_range(low: float, high: float) -> str:
    return f"{say_number(low)} degrés" if low == high else f"entre {say_number(low)} et {say_number(high)} degrés"

def say_city(v: dict, first: bool) -> str:
    temperatures = say_range(v["t_min"], v["t_max"])
    text = f"à {v['ville']}, où il fera {temperatures}" if first else f"à {v['ville']}, {temperatures}"
    if v["pluie"] >= 1:
        unit = "millimètres" if v["pluie"] >= 2 else "millimètre"
        text += f" avec {say_number(v['pluie'])} {unit} de pluie"
    if v["vent"] >= WIND_THRESHOLD_KMH:
        text += f" et des rafales à {v['vent']} kilomètres heure"
    return text

def say_day(day: dict) -> str:
    """Une ou deux phrases par type de ciel, avec ses villes."""
    groups: dict[str, list[dict]] = {}
    for v in day["regions"].values():
        groups.setdefault(weather_code_to_text(v["weathercode"]), []).append(v)

    links = ("", "Ailleurs, ", "", "", "Par ailleurs, ")
    sentences = []
    for index, (sky, cities) in enumerate(groups.items()):
        link = links[index % len(links)]
        if index and index == len(groups) - 1:
            link = "Enfin, "
        phrase = SKY_PHRASES[sky][0]
        # Au-delà de quatre villes, la phrase devient trop longue à suivre
        for start in range(0, len(cities), 4):
            spoken = [say_city(v, i == 0) for i, v in enumerate(cities[start:start + 4])]
            listed = spoken[0] if len(spoken) == 1 else f"{', '.join(spoken[:-1])}, et {spoken[-1]}"
            opening = f"{link}{phrase}" if start == 0 else "même chose"
            sentences.append(f"{opening[0].upper()}{opening[1:]} {listed}.")
    return " ".join(sentences)

def say_trend(day: dict, index: int) -> str:
    """Résumé d'un jour à l'échelle du pays."""
    values = list(day["regions"].values())
    common = Counter(SKY_PHRASES[weather_code_to_text(v["weathercode"])][1] for v in values).most_common(2)
    skies = " et ".join(name for name, _ in common)
    lows, highs = [v["t_min"] for v in values], [v["t_max"] for v in values]
    wind = max(v["vent"] for v in values)
    opening = ("on attend surtout", "place surtout à", "il y aura surtout")[index % 3]
    return (
        f"{format_day(day)}, {opening} {skies}. "
        f"Le matin, il fera {say_range(min(lows), max(lows))}, et l'après-midi {say_range(min(highs), max(highs))}."
        + (f" Le vent soufflera jusqu'à {wind} kilomètres heure." if wind >= WIND_THRESHOLD_KMH else "")
    )

def national_bulletin(days: list[dict], hour_of_day: int) -> list[str]:
    """Aujourd'hui et demain ville par ville, puis la tendance : un bloc par partie.
    Écrit sans le modèle, qui mélangeait les villes et tournait des phrases lourdes."""
    today, tomorrow, *later = days
    blocks = []
    # Le soir, la journée est finie : on commence à demain
    if hour_of_day < 18:
        blocks.append(f"Commençons par ce {format_day(today).lower()}. {say_day(today)}")
        blocks.append(f"Passons à demain, {format_day(tomorrow).lower()}. {say_day(tomorrow)}")
    else:
        blocks.append(f"Voyons le temps de demain, {format_day(tomorrow).lower()}. {say_day(tomorrow)}")
    if later:
        blocks.append("Et pour la suite ? " + " ".join(say_trend(day, i) for i, day in enumerate(later)))
    blocks[0] = f"Bonjour, voici la météo. {blocks[0]}"
    blocks[-1] += " Voilà pour la météo."
    return blocks

def extract_source_name(url: str) -> str:
    """Extrait un nom de média lisible depuis une URL de flux RSS."""
    known_sources = {
        "lemonde.fr": "Le Monde",
        "lefigaro.fr": "Le Figaro",
        "liberation.fr": "Libération",
        "rfi.fr": "RFI",
        "franceinfo.fr": "France Info",
        "france24.com": "France 24",
        "bfmtv.com": "BFM TV",
        "nouvelobs.com": "Le Nouvel Obs",
        "mediapart.fr": "Mediapart",
        "leparisien.fr": "Le Parisien",
        "20minutes.fr": "20 Minutes",
        "rtl.fr": "RTL",
        "europe1.fr": "Europe 1",
        "lexpress.fr": "L'Express",
        "lepoint.fr": "Le Point",
    }

    for domain, name in known_sources.items():
        if domain in url:
            return name

    # Fallback : extraire le domaine brut
    match = re.search(r'https?://(?:www\.|feeds\.|rss\.)?([^/]+)', url)
    if match:
        return match.group(1)

    return "source inconnue"

def categorize(article: dict) -> str:
    """La rubrique d'une dépêche d'après son sujet : le flux ne suffit pas, les généralistes mêlent tout."""
    system_prompt = (
        "Tu classes une dépêche dans une seule rubrique, d'après son sujet principal.\n"
        + "\n".join(f"{key} : {covers}" for key, (_, covers) in CATEGORIES.items())
        + "\nRéponds par le seul nom de la rubrique."
    )
    answer = call_llm(f"Titre : {article['title']}\nDétails : {article['summary'][:400]}", system_prompt,
                      temperature=0.0, max_tokens=12, keep_alive="5m", repeat_penalty=1.0)
    plain = answer.upper().replace("É", "E")
    found = next((key for key in CATEGORIES if key in plain), None)
    if not found:
        log.warning(f"Rubrique non reconnue « {answer} » : {article['title']}")
    return found or "SOCIETE"

def anounce_news(rss_url: str, target_news_number: int) -> tuple[list[str], list[str]]:
    """Retourne le texte du flash, un bloc par sujet, et les titres traités."""
    system_prompt = (
        "Tu es un présentateur de journal radio. On te donne UNE dépêche : tu la racontes en 3 à 5 phrases.\n"
        "N'INVENTE RIEN et n'ajoute aucun commentaire : chaque fait, chiffre et nom propre doit venir du texte fourni, "
        "recopié tel quel. Ne complète rien de mémoire.\n"
        "Si la dépêche est courte, fais court.\n"
        "Pas de salutation, pas de transition, pas de conclusion, pas de markdown, pas de crochets ni de parenthèses.\n"
        "Jamais d'invitation à l'auditeur (« restez informés », « suivez notre direct », « restez avec nous », « à suivre »…) ni de renvoi vers un site ou un direct.\n"
        "Ne mentionne jamais les correspondants (« notre correspondant à… », « envoyé spécial ») ni le mot « direct » (« en direct », « le direct », « Direct : »…) : raconte seulement les faits.\n"
        "Réponds uniquement avec le texte qui sera lu à l'antenne."
    )
    urls = rss_url.split()
    selected_articles = fetch_and_rank_news(urls, int(target_news_number))

    if not selected_articles:
        raise GenerationError("Aucune nouvelle information après filtrage")

    for art in selected_articles:
        art["category"] = categorize(art)
        log.info(f"Rubrique {art['category']} : {art['title']}")
    # Les rubriques dans l'ordre du flash ; à l'intérieur, l'ordre de la sélection est gardé
    order = list(CATEGORIES)
    selected_articles.sort(key=lambda a: order.index(a["category"]))
    sources_str = ", ".join(sorted({a["source_name"] for a in selected_articles}))

    content = [f"Voici le flash info du {date}."]
    last_category = None
    # Une dépêche par appel : le modèle ne peut ni en oublier, ni les mélanger
    for index, art in enumerate(selected_articles, start=1):
        announced = CATEGORIES[art["category"]][0] if art["category"] != last_category else None
        last_category = art["category"]
        passage = call_llm(
            f"Titre : {art['title']}\nDétails : {art['summary']}",
            system_prompt, temperature=0.0, max_tokens=512,
            # Le modèle reste chargé d'une dépêche à l'autre
            keep_alive=KEEP_ALIVE if index == len(selected_articles) else "5m",
        )
        # La rubrique se lie à la phrase suivante : seule, elle hache le rythme
        content.append(f"{announced.rstrip('.')} : {passage}" if announced else passage)
    content.append(f"Ces informations nous ont été présentées par {sources_str}.")

    return content, [a['title'] for a in selected_articles]

# ---------------------------
# 🔊 Generate TTS
# ---------------------------
def split_for_tts(text: str) -> list[str]:
    """Des blocs de phrases entières, assez courts pour être synthétisés d'un seul tenant."""
    chunks = [""]
    for sentence in re.split(r'(?:(?<=[.!?…])|(?<=[.!?…]["»]))\s+', text):
        joined = f"{chunks[-1]} {sentence}".strip()
        if chunks[-1] and len(escape(joined).encode()) > TTS_MAX_BYTES:
            chunks.append(sentence)
        else:
            chunks[-1] = joined
    return chunks

async def synthesize_all(texts: list[str], voice: str, rate: str) -> list[list[dict]]:
    """Les fragments edge-tts de chaque texte, dans l'ordre des textes.
    Le service fournit l'audio à peine plus vite que la lecture : on lui envoie plusieurs textes à la fois."""
    slots = asyncio.Semaphore(TTS_PARALLEL)

    async def one(text):
        async with slots:
            for attempt in range(1, TTS_ATTEMPTS + 1):
                try:
                    return [chunk async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream()]
                except Exception as e:
                    if attempt == TTS_ATTEMPTS:
                        raise
                    log.warning(f"Synthèse vocale à refaire ({attempt}/{TTS_ATTEMPTS}) : {e}")
                    await asyncio.sleep(2 * attempt)

    return await asyncio.gather(*map(one, texts))


async def generate_audio_and_subs(blocks, voice, audio_path, srt_path):
    submaker = edge_tts.SubMaker()
    written = 0
    pause = SILENT_FRAME * round(TOPIC_PAUSE_SECONDS * TTS_BYTES_PER_SECOND / len(SILENT_FRAME))

    pieces = []  # (bloc, texte à dire)
    for index, text in enumerate(blocks):
        # Sans trait d'union, la voix dit « cybratak » pour « cyberattaque »
        text = re.sub(r"(?i)\b(cyber)(?=\w)", r"\1-", text)
        # Et « Grand et » pour « Grand Est », pris pour le verbe
        text = re.sub(r"\bGrand([ -])Est\b", r"Grand\1Este", text)
        pieces += [(index, piece) for piece in split_for_tts(text)]

    spoken = await synthesize_all([piece for _, piece in pieces], voice, VOICE_RATE)

    previous = 0
    with open(audio_path, "wb") as f:
        for (index, _), chunks in zip(pieces, spoken):
            if index != previous:
                written += f.write(pause)
                previous = index
            # Les sous-titres de ce texte commencent là où finit l'audio déjà écrit (unité : 100 ns)
            start = written * 10_000_000 // TTS_BYTES_PER_SECOND
            for chunk in chunks:
                if chunk["type"] == "audio":
                    written += f.write(chunk["data"])
                # MODIFICATION ICI : On accepte les phrases si les mots sont absents
                elif chunk["type"] in ["WordBoundary", "SentenceBoundary"]:
                    submaker.feed({**chunk, "offset": chunk["offset"] + start})

    # On vérifie si on a récupéré quelque chose
    # Les sous-titres retrouvent l'orthographe d'origine
    subtitles = re.sub(r"(?i)\b(cyber)-(?=\w)", r"\1", submaker.get_srt())
    subtitles = re.sub(r"\bGrand([ -])Este\b", r"Grand\1Est", subtitles)

    with open(srt_path, "w", encoding="utf-8") as f:
        if srt_path.endswith(".vtt"):
            f.write("WEBVTT\n\n")
            vtt_content = re.sub(r'(\d),(\d)', r'\1.\2', subtitles)
            f.write(vtt_content)
        else:
            f.write(subtitles)

def generate_audio_and_subs_local(blocks, audio_path, srt_path):
    """Même sortie qu'avec edge-tts, mais la voix vient du serveur VOIX_URL."""
    writer = voix_perso.WavWriter(audio_path)
    all_cues = []
    try:
        for index, text in enumerate(blocks):
            if index:
                writer.silence(TOPIC_PAUSE_SECONDS)
            wav, phrases = voix_perso.synthesize(text)
            all_cues += voix_perso.cues(phrases, writer.add(wav))
    finally:
        writer.close()
    voix_perso.write_vtt(srt_path, all_cues)

def produce_audio(content: str | list[str], name: str) -> None:
    """Écrit <name>.wav et <name>.vtt, sans jamais laisser de fichier partiel.

    Une liste donne un bloc par sujet, séparés par une pause."""
    blocks = [content] if isinstance(content, str) else content
    blocks = [text for text in map(clean_text, blocks) if text]
    if not blocks:
        raise GenerationError("Texte vide après nettoyage")

    audio_path, srt_path = f"./{name}.wav", f"./{name}.vtt"
    tmp_audio, tmp_srt = f"./{name}.tmp.wav", f"./{name}.tmp.vtt"
    try:
        if voix_perso.enabled():
            generate_audio_and_subs_local(blocks, tmp_audio, tmp_srt)
        else:
            asyncio.run(generate_audio_and_subs(blocks, VOICE, tmp_audio, tmp_srt))
        # Les sous-titres d'abord : la présence du .wav signale que tout est prêt
        os.replace(tmp_srt, srt_path)
        os.replace(tmp_audio, audio_path)
    finally:
        for path in (tmp_audio, tmp_srt):
            if os.path.exists(path):
                os.remove(path)

# ---------------------------
# 🚀 Entry point
# ---------------------------
# commande -> nombre d'arguments attendus
COMMANDS = {
    "news": 2,
    "meteo": 0,
    "meteo_ville": 1, "meteo_ville_demain": 1, "meteo_ville_semaine": 1,
}

def run(command: str, args: list[str]) -> None:
    match command:
        case "news":
            content, titles = anounce_news(args[0], int(args[1]))
            produce_audio(content, "news")
            # Seulement maintenant : un échec ne doit pas faire perdre ces actualités
            save_history(titles)

        case "meteo":
            days = OpenMeteoClient().get_national_weekly_forecast()
            produce_audio(national_bulletin(days, datetime.now().hour), "weather")

        case "meteo_ville":
            weather = OpenMeteoClient().get_weather_by_city(args[0])
            produce_audio(anounce_weather(weather), "weather")

        case "meteo_ville_demain":
            weather = OpenMeteoClient().get_weather_by_city(args[0])
            produce_audio(anounce_weather_tomorrow(weather), "weather")

        case "meteo_ville_semaine":
            weather = OpenMeteoClient().get_weather_by_city(args[0])
            produce_audio(anounce_weather_week(weather), "weather")

def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS or len(argv) - 1 < COMMANDS[argv[0]]:
        log.error(f"Usage : main.py <{'|'.join(COMMANDS)}> [arguments]")
        return 2
    try:
        run(argv[0], argv[1:])
    except Exception:
        log.exception(f"Échec de la génération « {argv[0]} »")
        return 1
    log.info(f"Génération « {argv[0]} » terminée.")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
