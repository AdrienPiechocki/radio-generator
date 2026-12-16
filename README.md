# Radio Genetrator

Generate radio audios (with subtitles) in French.

## Usage

```bash
./run.sh "news" "rss feed url" 5        # generate news (5 articles selected)
./run.sh "meteo_ville" "city"           # generate forecast for a city
./run.sh "meteo_ville_demain" "city"    # generate tomorrow's forecast for a city
./run.sh "meteo_ville_semaine" "city"   # generate next 5 days' forecast for a city
./run.sh "meteo"                        # full bulletin for France: today, tomorrow, coming days
```

## Custom voice (optional)

By default the voice comes from `edge-tts`. If the environment variable `VOIX_URL` points to a compatible
text-to-speech server (`POST {VOIX_URL}/tts` with `{"text": "..."}`, answering `{"wav_b64", "phrases": [{"texte", "debut", "fin"}]}`),
the audio is spoken by that server instead and the output is a real WAV file. No voice or model is shipped with this
repository. If the server is unreachable, the generation fails: there is no silent fallback to another voice.

```bash
VOIX_URL=http://127.0.0.1:8123 ./run.sh "meteo"
```

## On-demand model loading

The model is unloaded from Ollama right after each call. Settings:

| Variable | Default | Role |
|----------|---------|------|
| `RADIO_MODEL` | `gemma4:latest` | Ollama model |
| `RADIO_KEEP_ALIVE` | `0` | How long Ollama keeps the model loaded, e.g. `5m` to chain generations |

The script exits with a non-zero code if generation fails; no partial `.wav` / `.vtt` is written.
