# where_to_go_suitcase
The suitcase that tells you where to find the best weather

## Weather Heatmap Script

This project can search a circular region around a center location, score weather quality,
and generate a heatmap for the selected forecast period.

The heatmap is rendered with Plotly as an interactive map (zoom, pan, hover details).

It uses the Open-Meteo APIs:
- Geocoding API for location lookup
- Forecast API for hourly weather data

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run

Example: search best weather within 50 km around Kortrijk for 1 day forecast.

```bash
python main.py --center "Kortrijk, Belgium" --radius-km 50 --period 1-day
```

Supported period presets:
- `half-day` (12h)
- `1-day` (24h)
- `4-days` (96h)
- `1-week` (168h)

You can also use explicit hours:

```bash
python main.py --center "Kortrijk, Belgium" --radius-km 50 --hours 36
```

Common options:
- `--grid-km 5`: distance between sample points (smaller means finer map but more API calls)
- `--output weather_heatmap.html`: output interactive map path
- `--csv weather_scores.csv`: output table path
- `--best-top-n 5`: show top N best points in terminal

### Output

The script writes:
- an interactive heatmap HTML file (default: `weather_heatmap.html`)
- a CSV with sampled locations and their weather score (default: `weather_scores.csv`)

### Weather Score

The score is in range 0-100 and blends:
- pleasant temperature (closer to ~22C)
- less precipitation
- less cloud cover
- low to moderate wind

Weights:
- temperature 35%
- precipitation 35%
- cloud cover 20%
- wind 10%
