# Air Quality Analysis Dashboard

A Streamlit dashboard for exploring air pollution data, predicting pollutant
levels and air quality category from environmental inputs, and viewing live
air quality readings for US cities via the OpenAQ API.

**Live demo:** https://live-pollutant-predictor.streamlit.app/

## Features

- **EDA** — distributions, boxplots, and correlation heatmap for the pollution dataset
- **Prediction** — adjustable inputs for temperature, humidity, population
  density, and proximity to industrial areas, producing a predicted air
  quality category and predicted pollutant levels (PM2.5, PM10, NO2, SO2, CO)
  via RandomForest models trained on the fly
- **Live Air Quality** — city selection with current sensor readings pulled
  from OpenAQ

## Project Structure

```
.
├── app.py                          # Main Streamlit app
├── updated_pollution_dataset.csv   # Training data for EDA/Prediction
├── filtered_cities.csv             # City -> OpenAQ Location ID mapping
├── requirements.txt
├── .env.example                    # Template for local .env (not tracked)
├── .gitignore
└── scripts/
    ├── fetch_locations.py          # Data prep: pull OpenAQ US locations
    └── build_filtered_cities.py    # Data prep: build filtered_cities.csv
```

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Copy the example environment file and add an OpenAQ API key (free,
   available at openaq.org). This is required for the "Live Air Quality"
   section:

   ```bash
   cp .env.example .env
   ```

   Then edit `.env`:

   ```
   OPENAQ_API_KEY=your_key_here
   ```

3. Launch the app:

   ```bash
   streamlit run app.py
   ```

## Regenerating `filtered_cities.csv`

`filtered_cities.csv` is pre-built and checked into the repo, so no
regeneration is needed to run the app. To refresh it with the latest OpenAQ
locations:

```bash
python scripts/fetch_locations.py        # -> US-location_ids_and_cities.csv
python scripts/build_filtered_cities.py  # -> filtered_cities.csv
```

`fetch_locations.py` requires `OPENAQ_API_KEY` (loaded from `.env`).
`build_filtered_cities.py` does not call the API; it requires `uscities.csv`
(the SimpleMaps US Cities database) to be present in the project root.

## Tech Stack

Python, Streamlit, pandas, NumPy, scikit-learn, seaborn, Matplotlib, Plotly,
OpenAQ API