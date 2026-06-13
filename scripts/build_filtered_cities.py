"""
Match OpenAQ US locations (from fetch_locations.py output) against the
SimpleMaps US cities list, producing filtered_cities.csv, which is
the city dropdown source used by the "Live Air Quality" section of app.py.
 
Inputs:
    US-location_ids_and_cities.csv  (from fetch_locations.py)
    uscities.csv                    (SimpleMaps US Cities database)
 
Output:
    filtered_cities.csv
 
Usage:
    python scripts/build_filtered_cities.py
"""

import re
import pandas as pd
 
us_df = pd.read_csv('US-location_ids_and_cities.csv')
cities_df = pd.read_csv('uscities.csv')
 
 
def clean_city_name(name):
    """Lowercase, strip whitespace, and remove non-letter characters so
    city names from different sources can be compared reliably."""
    name = str(name).strip().lower()
    name = re.sub(r'[^a-z ]', '', name)
    name = re.sub(r'\s+', ' ', name)
    return name
 
 
us_df['city_clean'] = us_df['City Name'].apply(clean_city_name)
cities_df['city_clean'] = cities_df['city'].apply(clean_city_name)
 
us_city_names = us_df['city_clean'].tolist()
 
 
def city_in_usdf(city, us_city_names):
    """True if `city` appears as a substring of any OpenAQ location name."""
    return any(city in us_name for us_name in us_city_names)
 
 
# Keep only cities that have a matching OpenAQ monitoring location
filtered_cities = cities_df[
    cities_df['city_clean'].apply(lambda city: city_in_usdf(city, us_city_names))
].copy()
 
 
def get_first_matching_id(city, us_df):
    """Return the first OpenAQ Location ID whose name contains `city`."""
    matches = us_df[us_df['city_clean'].str.contains(city)]
    if not matches.empty:
        return matches.iloc[0]['Location ID']
    return None
 
 
filtered_cities['Location ID'] = filtered_cities['city_clean'].apply(
    lambda city: get_first_matching_id(city, us_df)
)
 
filtered_cities.to_csv("filtered_cities.csv", index=False)
print(f"Saved {len(filtered_cities)} cities to filtered_cities.csv")