"""
Fetch US location IDs and names from the OpenAQ v3 API and save them 
to US-location_ids_and_cities.csv.

Only re-run this file if updated list of OpenAQ monitoring locations is desired.

Usage:
    export OPENAQ_API_KEY="your-key-here"
    python scripts/fetch_locations.py
"""

import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("OPENAQ_API_KEY")
if not API_KEY:
    raise SystemExit("Set the OPENAQ_API_KEY environment variable before running this script.")

RESULTS_PER_PAGE = 1000
MAX_PAGES = 20  # adjust if OpenAQ has more US locations than this covers

location_data = {}

for page in range(1, MAX_PAGES + 1):
    print(f"Fetching data from page {page}...")
    api_url = f"https://api.openaq.org/v3/locations?country=US&limit={RESULTS_PER_PAGE}&page={page}"
    headers = {"X-API-Key": API_KEY}
    response = requests.get(api_url, headers=headers)

    if response.status_code != 200:
        print(f"Request failed with status {response.status_code}, stopping.")
        break

    data = response.json()
    results = data.get('results', [])
    if not results:
        print("No more results, stopping.")
        break

    for location in results:
        if location["country"]["name"] == "United States":
            location_data[location['id']] = location['name']

    time.sleep(2)

# Save results
df = pd.DataFrame(
    list(location_data.items()), columns=["Location ID", "City Name"]
)
df.to_csv("US-location_ids_and_cities.csv", index=False)
print(f"Saved {len(df)} locations to US-location_ids_and_cities.csv")