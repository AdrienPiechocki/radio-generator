import requests
from dataclasses import dataclass
from typing import List, Dict, Optional
from datetime import datetime


# =========================
# MODELES
# =========================

@dataclass
class CurrentWeather:
    temperature: float
    windspeed: float
    winddirection: int
    weathercode: int
    time: str
    interval: int
    is_day: bool

@dataclass
class DailyForecast:
    date: datetime
    temp_max: float
    temp_min: float
    precipitation_sum: float
    wind_speed_max: float
    wind_direction: int
    weathercode: int
    sunrise: str
    sunset: str


@dataclass
class WeatherResult:
    city: str
    country: str
    latitude: float
    longitude: float
    current: CurrentWeather
    forecast: List[DailyForecast]


# Une ville de référence par région métropolitaine (lat, lon)
REGIONS = {
    "Auvergne-Rhône-Alpes": (45.76, 4.84),        # Lyon
    "Bourgogne-Franche-Comté": (47.32, 5.04),     # Dijon
    "Bretagne": (48.11, -1.68),                   # Rennes
    "Centre-Val de Loire": (47.90, 1.90),         # Orléans
    "Corse": (41.93, 8.74),                       # Ajaccio
    "Grand Est": (48.57, 7.75),                   # Strasbourg
    "Hauts-de-France": (50.63, 3.06),             # Lille
    "Île-de-France": (48.86, 2.35),               # Paris
    "Normandie": (49.44, 1.10),                   # Rouen
    "Nouvelle-Aquitaine": (44.84, -0.58),         # Bordeaux
    "Occitanie": (43.60, 1.44),                   # Toulouse
    "Pays de la Loire": (47.22, -1.55),           # Nantes
    "Provence-Alpes-Côte d'Azur": (43.30, 5.37),  # Marseille
}

HTTP_TIMEOUT = 15


# =========================
# CLIENT
# =========================

class OpenMeteoClient:
    GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
    WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

    # -------------------------
    # GEO
    # -------------------------
    def get_coordinates(self, city: str, country: Optional[str] = None):
        params = {
            "name": city,
            "count": 5,
            "language": "fr",
            "format": "json"
        }

        r = requests.get(self.GEO_URL, params=params, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        data = r.json()

        if "results" not in data:
            raise ValueError(f"Ville non trouvée : {city}")

        results = data["results"]

        if country:
            results = [x for x in results if x["country"].lower() == country.lower()]
            if not results:
                raise ValueError(f"Aucune correspondance pour {city} en {country}")

        best = results[0]

        return {
            "name": best["name"],
            "country": best["country"],
            "latitude": best["latitude"],
            "longitude": best["longitude"]
        }

    # -------------------------
    # WEATHER SIMPLE
    # -------------------------
    def get_weather(self, lat: float, lon: float):
        params = {
            "latitude": lat,
            "longitude": lon,
            "current_weather": True,
            "daily": [
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "wind_speed_10m_max",
                "wind_direction_10m_dominant",
                "weathercode",
                "sunrise",
                "sunset"
            ],
            "timezone": "auto"
        }

        r = requests.get(self.WEATHER_URL, params=params, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json()

    def get_weather_by_city(self, city: str, country: Optional[str] = None) -> WeatherResult:
        loc = self.get_coordinates(city, country)
        data = self.get_weather(loc["latitude"], loc["longitude"])

        current = data["current_weather"]

        daily = data["daily"]

        forecast = [
            DailyForecast(
                date=datetime.strptime(daily["time"][i], "%Y-%m-%d"),
                temp_max=daily["temperature_2m_max"][i],
                temp_min=daily["temperature_2m_min"][i],
                precipitation_sum=daily["precipitation_sum"][i],
                wind_speed_max=daily["wind_speed_10m_max"][i],
                wind_direction=daily["wind_direction_10m_dominant"][i],
                weathercode=daily["weathercode"][i],
                sunrise=daily["sunrise"][i],
                sunset=daily["sunset"][i],
            )
            for i in range(len(daily["time"]))
        ]

        return WeatherResult(
            city=loc["name"],
            country=loc["country"],
            latitude=loc["latitude"],
            longitude=loc["longitude"],
            current=CurrentWeather(**current),
            forecast=forecast
        )

    # -------------------------
    # NATIONAL WEEKLY
    # -------------------------
    def get_national_weekly_forecast(self, days: int = 5) -> List[Dict]:
        params = {
            "latitude": ",".join(str(lat) for lat, _ in REGIONS.values()),
            "longitude": ",".join(str(lon) for _, lon in REGIONS.values()),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weathercode,wind_speed_10m_max",
            "timezone": "Europe/Paris",
            "forecast_days": days,
        }

        r = requests.get(self.WEATHER_URL, params=params, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        responses = r.json()

        if len(responses) != len(REGIONS):
            raise ValueError(f"Réponse météo incomplète : {len(responses)}/{len(REGIONS)} régions")

        results = []
        for day_idx, date in enumerate(responses[0]["daily"]["time"]):
            regions = {}
            for region, response in zip(REGIONS, responses):
                d = response["daily"]
                regions[region] = {
                    "t_max": round(d["temperature_2m_max"][day_idx]),
                    "t_min": round(d["temperature_2m_min"][day_idx]),
                    "pluie": round(d["precipitation_sum"][day_idx]),
                    "vent": round(d["wind_speed_10m_max"][day_idx]),
                    "weathercode": d["weathercode"][day_idx],
                }
            results.append({"date": date, "regions": regions})

        return results

    def get_national_today_forecast(self) -> Dict:
        weekly = self.get_national_weekly_forecast()

        if not weekly:
            raise ValueError("Aucune donnée disponible")

        return weekly[0]

    def get_national_tomorrow_forecast(self) -> Dict:
        weekly = self.get_national_weekly_forecast()

        if len(weekly) < 2:
            raise ValueError("Pas assez de données pour demain")

        return weekly[1]

# =========================
# TEST
# =========================

if __name__ == "__main__":
    client = OpenMeteoClient()

    print("Test ville :")
    w = client.get_weather_by_city("Paris", "France")
    print(w.forecast)

