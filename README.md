# Air Quality Analysis Dashboard

A Streamlit dashboard for exploring air pollution data, predicting pollutant
levels / air quality category from environmental inputs, and viewing live
air quality readings for US cities via the OpenAQ API.

## Features

- **EDA** — distributions, boxplots, and correlation heatmap for the pollution dataset
- **Prediction** — adjust temperature, humidity, population density, and
  proximity to industrial areas to get a predicted air quality category and
  predicted pollutant levels (PM2.5, PM10, NO2, SO2, CO), via RandomForest
  models trained on the fly
- **Live Air Quality** — pick a US city and pull current sensor readings
  from OpenAQ

## Project structure

```
.
├── app.py                          # Main Streamlit app
├── updated_pollution_dataset.csv   # Training data for EDA/Prediction
├── filtered_cities.csv             # City -> OpenAQ Location ID mapping
├── requirements.txt
├── .env.example                    # Template for your local .env (not tracked)
├── .gitignore
└── scripts/
    ├── fetch_locations.py          # (data prep) pull OpenAQ US locations
    └── build_filtered_cities.py    # (data prep) build filtered_cities.csv
```

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Get a free API key from [OpenAQ](https://openaq.org). Copy the example
   env file and add your key (needed for the "Live Air Quality" section):

   ```bash
   cp .env.example .env
   ```

   Then open `.env` and replace the placeholder:

   ```
   OPENAQ_API_KEY=your_key_here
   ```

   The app loads this automatically via `python-dotenv` — no need to
   `export` it manually. `.env` is gitignored, so your key stays local.

3. Run the app:

   ```bash
   streamlit run app.py
   ```

## Regenerating `filtered_cities.csv`

`filtered_cities.csv` is pre-built and checked in, so you don't need to run
anything to use the app. If you want to regenerate it (e.g. to pick up new
OpenAQ locations):

```bash
python scripts/fetch_locations.py        # -> US-location_ids_and_cities.csv
python scripts/build_filtered_cities.py  # -> filtered_cities.csv
```

`fetch_locations.py` loads `OPENAQ_API_KEY` from `.env`. `build_filtered_cities.py`
doesn't call the API — it just needs `uscities.csv` (the
SimpleMaps US Cities database) to be present in the project root.