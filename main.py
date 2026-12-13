import sys
import asyncio
import edge_tts
import re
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
MODEL = os.getenv("RADIO_MODEL", "gemma3n")
# Durée pendant laquelle Ollama garde le modèle en mémoire après un appel.
# "0" = déchargement immédiat (génération à la demande). Ex : "5m" pour enchaîner.
KEEP_ALIVE = os.getenv("RADIO_KEEP_ALIVE", "0")
# Fenêtre de contexte : doit contenir les dépêches ET la réponse
NUM_CTX = 8192
MAX_SUMMARY_CHARS = 1500
HTTP_TIMEOUT = 15
MAX_RETRIES = 3
VOICE = "fr-FR-HenriNeural"

# Seuil en km/h à partir duquel le vent est mentionné
WIND_THRESHOLD_KMH = 50
# Nombre de jours de titres conservés
HISTORY_DAYS = 3
SIMILARITY_THRESHOLD = 0.6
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
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() > SIMILARITY_THRESHOLD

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

    # 2. Sélection équilibrée par source
    sources = list({a["source_name"] for a in filtered_articles})
    per_source: dict[str, list[dict]] = {s: [] for s in sources}
    for art in filtered_articles:
        per_source[art["source_name"]].append(art)

    selected = []
    # Round-robin entre les sources pour garantir la diversité
    min_per_source = max(1, top_k // len(sources))
    for s in sources:
        selected.extend(per_source[s][:min_per_source])

    # Compléter jusqu'à top_k avec les articles restants
    selected_ids = {id(a) for a in selected}
    for art in filtered_articles:
        if len(selected) >= top_k:
            break
        if id(art) not in selected_ids:
            selected.append(art)
            selected_ids.add(id(art))

    log.info(f"Articles sélectionnés : {len(selected)}")
    return selected[:top_k]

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

            if "content" in entry:
                summary = entry.content[0].value
            else:
                summary = entry.get("summary", "") or entry.get("description", "")

            summary = clean_html(summary)[:MAX_SUMMARY_CHARS]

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
    top_articles = select_top_news(all_articles, top_k=target_news_number,
                                   history=history, today_titles=today_titles)

    return top_articles

# ---------------------------
# 🔧 LLM utilities
# ---------------------------
class GenerationError(Exception):
    """La génération a échoué : aucun fichier ne doit être produit."""

def call_llm(prompt: str, system_prompt: str, temperature: float = 1.0, max_tokens: int = 1024) -> str:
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
                    "repeat_penalty": 1.2,
                    "num_predict": max_tokens,
                    "num_ctx": NUM_CTX,
                },
                keep_alive=KEEP_ALIVE,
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

def anounce_podcast(topic):
    system_prompt = "Tu es un animateur radio dynamique. \n Tu DOIS répondre aux prompts en une seule phrase simple et assez courte. \nFais comme si tu étais en direct à la radio. \n Pas d'emoji dans ta réponse ; tout doit être lisible par synthèse vocale."
    prompt = f"Tu dois annoncer le prochain podcast dont le sujet est : \"{topic}\""
    return call_llm(prompt, system_prompt)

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


def announce_weather_national(data):
    system_prompt = (
        f"Tu es un présentateur météo radio. Nous sommes le {date}, il est {hour}.\n"
        "N'invente rien et base toi uniquement sur ce qui t'es donné en prompt.\n"
        "Ne mentionne ni site web, ni application, ni réseaux sociaux.\n"
        "Synthétise les données pour ne pas trop te répéter."
    )
    
    context = ""
    for i, d in enumerate(data):
        dt = datetime.strptime(d['date'], "%Y-%m-%d")
        # Format : "Vendredi 24 avril"
        jour_nom = format_date(dt, format='EEEE d MMMM', locale='fr_FR').capitalize()
        details = []
        for region, v in d['regions'].items():
            wind = f", vent fort {v['vent']} km/h" if v["vent"] >= WIND_THRESHOLD_KMH else ""
            details.append(f"{region}: {v['t_max']}°C ({weather_code_to_text(v['weathercode'])}, {v['pluie']}mm de pluie{wind})")
        reg_details = ", ".join(details)
        context += f"{jour_nom} : {reg_details}\n\n"
    
    prompt = f"DONNÉES MÉTÉO :\n{context}\n\nRédige le bulletin radio :"
    return call_llm(prompt, system_prompt, temperature=0.3)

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

def anounce_news(rss_url: str, target_news_number: int) -> tuple[str, list[str]]:
    """Retourne le texte du flash et les titres traités."""
    system_prompt = (
        "Tu es un présentateur de journal radio expérimenté sur une grande antenne nationale.\n"
        "Ton objectif est de transformer des dépêches brutes en un flash info fluide, vivant et structuré.\n"
        "\n"
        "STRUCTURE OBLIGATOIRE :\n"
        "- Regroupe les articles par grandes thématiques : International, France, Justice, Culture, Économie, etc.\n"
        "- Commence chaque thématique par une phrase de transition naturelle (ex: 'Sur le plan international...', 'En France maintenant...', 'Du côté de la justice...', 'Dans l'actualité culturelle...', 'Côté économie...').\n"
        "- Entre chaque article d'une même thématique, utilise des connecteurs logiques (ex: 'Toujours à l'international...', 'Dans un autre registre...', 'Par ailleurs...', 'On enchaîne avec...').\n"
        "\n"
        "RÈGLES ABSOLUES :\n"
        "- N'annonce QUE les thématiques pour lesquelles tu as une dépêche. Ne dis JAMAIS qu'il n'y a pas d'information dans une rubrique.\n"
        "- N'INVENTE RIEN. Chaque fait, chiffre, nom propre doit provenir EXACTEMENT du texte fourni.\n"
        "- COPIE les noms propres tels quels depuis les dépêches. N'en déduis ou n'en corriges AUCUN.\n"
        "- INTERDIT : compléter ou corriger un nom propre depuis ta mémoire. Si le texte dit 'pape Léon XIV', tu écris 'pape Léon XIV', jamais 'pape François'.\n"
        "- INTERDIT : Ne mentionne jamais deux fois la même information, même si elle apparaît dans deux dépêches différentes.\n"
        "- INTERDIT : les formulations 'retour sur', 'rappel de', 'récapitulatif', 'bilan de la semaine'. Le flash info est toujours présenté comme actuel et en direct.\n"
        "- Chaque changement de zone géographique ou de thématique doit être explicitement annoncé par une phrase de transition.\n"
        "- Si tu n'es pas certain d'un nom propre, utilise une formulation générique ('le pape', 'le président', 'le ministre') plutôt que d'inventer.\n"
        "- Développe chaque article avec les détails du résumé : chiffres, lieux, noms, causes, conséquences.\n"
        "- Commence DIRECTEMENT par la phrase d'accueil radio, sans aucune introduction sur ce que tu vas faire.\n"
        "- Termine par une courte conclusion de clôture.\n"
        "\n"
        "CONTRAINTES TECHNIQUES :\n"
        "- Aucune indication de mise en scène entre crochets ou parenthèses.\n"
        "- Aucun markdown (pas de **, ##, tirets de liste, numérotation).\n"
        "- Tu n'as pas de correspondant ou d'intervenant, ne pas en parler.\n"
        "- Réponds uniquement avec le texte qui sera lu par la synthèse vocale.\n"
    )
    all_articles = []
    urls = rss_url.split()
    selected_articles = fetch_and_rank_news(urls, int(target_news_number))

    if not selected_articles:
        raise GenerationError("Aucune nouvelle information après filtrage")

    # Construire le contexte avec la source pour chaque article
    sources_uniques = sorted(list({a.get("source_name") for a in selected_articles}))
    sources_str = ", ".join(sources_uniques)

    # 2. Construire le contexte pour le LLM
    formatted_news = ""
    for art in selected_articles:
        formatted_news += (
            f"SOURCE DE CETTE DÉPÊCHE : {art['source_name']}\n" # Source spécifique à l'article
            f"Titre : {art['title']}\n"
            f"Détails : {art['summary']}\n\n"
        )

    prompt = (
        f"Nous sommes le {date}. Il est {hour}\n"
        f"Voici les dépêches à traiter :\n\n{formatted_news}\n"
        "CONSIGNES DE RÉDACTION :\n"
        "- Analyse bien le lieu de l'action : si un article parle de la Cour Suprême américaine, ne le place PAS en rubrique 'France'.\n"
        "- INTERDICTION ABSOLUE de répéter deux fois le même sujet (ex: si deux dépêches parlent des mêmes choses, fusionne-les ou choisis la meilleure).\n"
        f"- Termine obligatoirement par cette phrase exacte : 'Ces informations nous ont été présentées par {sources_str}.'"
    )

    content = call_llm(prompt, system_prompt, temperature=0.0, max_tokens=4096)
    return content, [a['title'] for a in selected_articles]

# ---------------------------
# 🔊 Generate TTS
# ---------------------------
async def generate_audio_and_subs(text, voice, audio_path, srt_path):
    communicate = edge_tts.Communicate(text, voice)
    submaker = edge_tts.SubMaker()

    with open(audio_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            # MODIFICATION ICI : On accepte les phrases si les mots sont absents
            elif chunk["type"] in ["WordBoundary", "SentenceBoundary"]:
                submaker.feed(chunk)

    # On vérifie si on a récupéré quelque chose
    subtitles = submaker.get_srt()

    with open(srt_path, "w", encoding="utf-8") as f:
        if srt_path.endswith(".vtt"):
            f.write("WEBVTT\n\n")
            vtt_content = re.sub(r'(\d),(\d)', r'\1.\2', subtitles)
            f.write(vtt_content)
        else:
            f.write(subtitles)

def produce_audio(content: str, name: str) -> None:
    """Écrit <name>.wav et <name>.vtt, sans jamais laisser de fichier partiel."""
    text = clean_text(content)
    if not text:
        raise GenerationError("Texte vide après nettoyage")

    audio_path, srt_path = f"./{name}.wav", f"./{name}.vtt"
    tmp_audio, tmp_srt = f"./{name}.tmp.wav", f"./{name}.tmp.vtt"
    try:
        asyncio.run(generate_audio_and_subs(text, VOICE, tmp_audio, tmp_srt))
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
    "podcast": 1, "news": 2,
    "meteo": 0, "meteo_demain": 0, "meteo_semaine": 0,
    "meteo_ville": 1, "meteo_ville_demain": 1, "meteo_ville_semaine": 1,
}

def run(command: str, args: list[str]) -> None:
    match command:
        case "podcast":
            produce_audio(anounce_podcast(args[0]), "announce")

        case "news":
            content, titles = anounce_news(args[0], int(args[1]))
            produce_audio(content, "news")
            # Seulement maintenant : un échec ne doit pas faire perdre ces actualités
            save_history(titles)

        case "meteo":
            data = OpenMeteoClient().get_national_today_forecast()
            produce_audio(announce_weather_national([data]), "weather")

        case "meteo_demain":
            data = OpenMeteoClient().get_national_tomorrow_forecast()
            produce_audio(announce_weather_national([data]), "weather")

        case "meteo_semaine":
            data = OpenMeteoClient().get_national_weekly_forecast()
            produce_audio(announce_weather_national(data), "weather")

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
