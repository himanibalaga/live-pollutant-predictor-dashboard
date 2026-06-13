"""
Air Quality Analysis Dashboard
-------------------------------
A Streamlit app with three sections:
  - EDA: explore the pollution dataset (distributions, correlations)
  - Prediction: predict Air Quality category + pollutant levels from
    user-provided environmental inputs (trains RandomForest models on the fly)
  - Live Air Quality: pull live sensor readings for a chosen US city from OpenAQ

Run with: streamlit run app.py
"""

import os
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Load variables from .env (if present) into the environment
load_dotenv()

# OpenAQ API key
OPENAQ_API_KEY = os.environ.get("OPENAQ_API_KEY", "")

POLLUTANTS = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO']
FEATURES = ['Temperature', 'Humidity', 'Proximity_to_Industrial_Areas', 'Population_Density']

# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------

@st.cache_data
def load_and_clean_data():
    """Load the pollution dataset, remove outliers (IQR), log-transform
    skewed pollutant columns, and fill missing values."""
    df = pd.read_csv('updated_pollution_dataset.csv')

    def remove_outliers(df, columns):
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        return df

    df = remove_outliers(df, POLLUTANTS + FEATURES)

    # Log-transform skewed pollutant columns to stabilize variance
    for pollutant in POLLUTANTS:
        df[pollutant] = np.log1p(df[pollutant])

    # Fill missing values: median for numeric, mode for categorical
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    if len(categorical_cols) > 0:
        df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])

    return df


df_removed_outliers = load_and_clean_data()

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    '<span style="color: #fff; font-weight: bold; font-size: 1.1em;">Choose a section</span>',
    unsafe_allow_html=True,
)
section = st.sidebar.selectbox(
    "Choose a section", ("EDA", "Prediction", "Live Air Quality"), label_visibility='collapsed'
)

st.markdown("""
    <style>
    .stApp { background-color: #f4fbf4; font-family: 'Segoe UI', 'Roboto', sans-serif; }
    section[data-testid="stSidebar"] { background-color: #22543d; color: #fff; }
    h1, h2, h3, h4 { color: #22543d; font-family: 'Segoe UI', 'Roboto', sans-serif; }
    .css-1iyq8pb { background-color: #22543d !important; color: #fff !important; }
    .stButton>button {
        background-color: #38a169 !important; color: #fff !important;
        border-radius: 8px; border: none; padding: 0.5em 1.5em;
        font-size: 1.1em; transition: background 0.3s;
    }
    .stButton>button:hover { background-color: #22543d !important; color: #fff !important; }
    .stSelectbox>div>div>div { background-color: #e6f4ea; color: #22543d; border-radius: 8px; }
    .stSlider>div>div>div { background-color: #e6f4ea; }
    .stMarkdown h3 { color: #38a169; }
    input[type=range]::-webkit-slider-thumb { background: #38a169; border: 2px solid #22543d; }
    input[type=range]::-webkit-slider-runnable-track { background: #c6f6d5; }
    input[type=range]::-moz-range-thumb { background: #38a169; border: 2px solid #22543d; }
    input[type=range]::-moz-range-track { background: #c6f6d5; }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div style='background-color: #22543d; padding: 1.5em; border-radius: 10px; margin-bottom: 2em;'>
        <h1 style='color: #fff; text-align: center;'>Air Quality Analysis Dashboard</h1>
        <p style='color: #e6f4ea; text-align: center; font-size: 1.2em;'>
            Explore, predict, and monitor air quality across US cities.
        </p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section: EDA
# ---------------------------------------------------------------------------
if section == "EDA":
    st.subheader('Exploratory Data Analysis (EDA)')

    st.write("### Dataset Overview")
    st.dataframe(df_removed_outliers)

    st.write("### Distribution of Pollutants")
    col1, col2 = st.columns(2)
    with col1:
        for pollutant in POLLUTANTS[:3]:
            st.subheader(f"Distribution of {pollutant}")
            fig, ax = plt.subplots(figsize=(5, 3))
            sns.histplot(df_removed_outliers[pollutant], kde=True, ax=ax)
            st.pyplot(fig)
    with col2:
        for pollutant in POLLUTANTS[3:]:
            st.subheader(f"Distribution of {pollutant}")
            fig, ax = plt.subplots(figsize=(5, 3))
            sns.histplot(df_removed_outliers[pollutant], kde=True, ax=ax)
            st.pyplot(fig)

    st.write("### Boxplot of Pollutants (With Outliers)")
    raw_df = pd.read_csv('updated_pollution_dataset.csv')
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=raw_df[POLLUTANTS], ax=ax)
    st.pyplot(fig)

    st.write("### Boxplot of Pollutants (Outliers Removed)")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=df_removed_outliers[POLLUTANTS], ax=ax)
    st.pyplot(fig)

    st.write("### Correlation Heatmap")
    df_numeric = df_removed_outliers.select_dtypes(include=['float64', 'int64'])
    corr_matrix = df_numeric.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, ax=ax)
    st.pyplot(fig)

# ---------------------------------------------------------------------------
# Section: Prediction
# ---------------------------------------------------------------------------
if section == "Prediction":
    st.subheader('Pollutant & Air Quality Prediction')

    # User-adjustable environmental inputs
    proximity_to_industry = st.slider("Proximity to Industrial Areas (km)", 2, 26, 13)
    population_density = st.slider("Population Density (people/km²)", 0, 1000, 500)
    temperature = st.slider("Temperature of Area (°C)", 0, 70, 30)
    humidity = st.slider("Humidity of Area (%)", 30, 150, 90)

    button_clicked = st.button("Predict")

    # Train an Air Quality classifier on the full cleaned dataset
    y1 = df_removed_outliers['Air Quality']
    X1 = df_removed_outliers.drop(columns=['Air Quality'])
    X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=420)

    model1 = RandomForestClassifier(n_estimators=200, random_state=42, oob_score=True)
    model1.fit(X1_train, y1_train)

    if button_clicked:
        accuracy = model1.score(X1_test, y1_test)
        st.write(f"Model Accuracy: {accuracy:.4f}")

        def predict_pollution_level(user_proximity, user_density):
            """Estimate the Air Quality category given user inputs, by filling
            in pollutant/temperature/humidity values from similar historical rows."""
            filtered_data = df_removed_outliers[
                (df_removed_outliers['Population_Density'] == user_density) &
                (df_removed_outliers['Proximity_to_Industrial_Areas'] == user_proximity)
            ]

            if filtered_data.empty:
                # Fall back to a +/-10% range around the requested values
                filtered_data = df_removed_outliers[
                    (df_removed_outliers['Population_Density'] >= user_density * 0.9) &
                    (df_removed_outliers['Population_Density'] <= user_density * 1.1) &
                    (df_removed_outliers['Proximity_to_Industrial_Areas'] >= user_proximity * 0.9) &
                    (df_removed_outliers['Proximity_to_Industrial_Areas'] <= user_proximity * 1.1)
                ]

            if filtered_data.empty:
                filtered_data = df_removed_outliers

            mean_values = filtered_data[['Temperature', 'Humidity'] + POLLUTANTS].mean()

            user_input = pd.DataFrame({
                'Temperature': [mean_values['Temperature']],
                'Humidity': [mean_values['Humidity']],
                'PM2.5': [mean_values['PM2.5']],
                'PM10': [mean_values['PM10']],
                'NO2': [mean_values['NO2']],
                'SO2': [mean_values['SO2']],
                'CO': [mean_values['CO']],
                'Proximity_to_Industrial_Areas': [user_proximity],
                'Population_Density': [user_density],
            })

            return model1.predict(user_input)[0]

        predicted_pollution_level = predict_pollution_level(proximity_to_industry, population_density)
        st.write(f"Predicted Pollution Level: {predicted_pollution_level}")

        # Confusion matrix for the classifier on the held-out test set
        pred_test = model1.predict(X1_test)
        label_encoder = LabelEncoder()
        encoded_labels = label_encoder.fit_transform(df_removed_outliers['Air Quality'])

        st.write("### Confusion Matrix")
        conf_matrix = confusion_matrix(y1_test, pred_test, labels=model1.classes_)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                    xticklabels=model1.classes_, yticklabels=model1.classes_)
        plt.xlabel('Predicted Value')
        plt.ylabel('Actual Value')
        st.pyplot(fig)

        # Per-pollutant regression models to predict pollutant levels from
        # the user's environmental inputs
        max_values = []
        pollutant_predictions = {}

        for pollutant in POLLUTANTS:
            X = df_removed_outliers[FEATURES]
            y_pollutant = df_removed_outliers[pollutant]
            max_values.append(y_pollutant.max())

            X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
                X, y_pollutant, test_size=0.25, random_state=42
            )
            model = RandomForestRegressor(n_estimators=200, random_state=42)
            model.fit(X_train_p, y_train_p)

            y_pred_p = model.predict(X_test_p)
            mae = np.mean(np.abs(y_test_p - y_pred_p))
            rmse = np.sqrt(mean_squared_error(y_test_p, y_pred_p))

            st.write(f"### Evaluation for {pollutant}")
            st.write(f"MAE: {mae:.2f}")
            st.write(f"RMSE: {rmse:.2f}")

            user_input_df = pd.DataFrame(
                [[temperature, humidity, proximity_to_industry, population_density]],
                columns=FEATURES,
            )
            pollutant_predictions[pollutant] = model.predict(user_input_df)[0]

        # Circular gauge charts for each predicted pollutant
        st.write("### Pollutant Predictions")

        def create_circular_chart(pollutant, percentage):
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=percentage,
                title={'text': f'{pollutant} Prediction'},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': 'black'},
                    'steps': [{'range': [0, 33], 'color': 'lightgreen'},
                              {'range': [33, 67], 'color': 'yellow'},
                              {'range': [67, 100], 'color': 'red'}],
                },
                number={'font': {'size': 30}, 'suffix': '%'},
            ))
            fig.update_layout(margin={'t': 0, 'b': 0, 'l': 0, 'r': 0}, height=120)
            return fig

        cols_per_row = 3
        for i in range(0, len(POLLUTANTS), cols_per_row):
            cols = st.columns(cols_per_row)
            for j, pollutant in enumerate(POLLUTANTS[i:i + cols_per_row]):
                predicted_value = pollutant_predictions[pollutant]
                percentage = (predicted_value / max_values[i + j]) * 100
                chart = create_circular_chart(pollutant, percentage)
                with cols[j]:
                    st.plotly_chart(chart)
                    st.write(f"Predicted {pollutant}: {predicted_value:.2f} µg/m³")

# ---------------------------------------------------------------------------
# Section: Live Air Quality (OpenAQ API)
# ---------------------------------------------------------------------------
if section == "Live Air Quality":

    if not OPENAQ_API_KEY:
        st.warning(
            "No OpenAQ API key found. Set the OPENAQ_API_KEY environment variable "
        )

    filtered_cities = pd.read_csv('filtered_cities.csv')
    filtered_cities['city'] = filtered_cities['city'].str.title()
    filtered_cities = filtered_cities.sort_values(by="city").drop_duplicates(subset=["city"])

    city_list = filtered_cities['city'].tolist()
    city_choice = st.selectbox("Choose a city:", city_list)

    matched = filtered_cities[filtered_cities['city'] == city_choice]
    location_id = matched['Location ID'].values[0] if not matched.empty else None

    def fetch_air_quality_data(api_key, location_id):
        """Fetch sensor metadata for a location and return the sensor ids,
        pollutant names, and units for pollutants."""
        location_url = f"https://api.openaq.org/v3/locations/{location_id}"
        headers = {"X-API-Key": api_key}
        response = requests.get(location_url, headers=headers)

        sensor_id, sensor_name, sensor_units = [], [], []
        city_name, locality_name = None, None

        if response.status_code == 200:
            data = response.json()
            if data.get('results'):
                result = data['results'][0]
                city_name = result.get('name')
                locality_name = result.get('locality')

                for sensor in result.get('sensors', []):
                    param = sensor["parameter"]["name"]
                    if param in ["pm25", "pm10", "no2", "so2", "co"]:
                        sensor_id.append(sensor['id'])
                        sensor_name.append(param)
                        sensor_units.append(sensor["parameter"]["units"])

        return sensor_id, sensor_name, sensor_units, city_name, locality_name

    @st.cache_data(show_spinner=True)
    def fetch_pollutant_data(api_key, location_id):
        """Fetch and average the latest measurements for each pollutant sensor
        at a location."""
        sensor_id, sensor_name, sensor_units, city_name, locality_name = fetch_air_quality_data(api_key, location_id)

        pollutant_values = {name: [] for name in set(sensor_name)}
        pollutant_units = {name: None for name in set(sensor_name)}

        for sid, name, unit in zip(sensor_id, sensor_name, sensor_units):
            sensor_url = f"https://api.openaq.org/v3/sensors/{sid}/measurements"
            headers = {"X-API-Key": api_key}
            response = requests.get(sensor_url, headers=headers)

            if response.status_code == 200:
                data = response.json()
                values = [m['value'] for m in data.get('results', [])]
                if values:
                    pollutant_values[name].append(np.mean(values))
                    if pollutant_units[name] is None:
                        pollutant_units[name] = unit

        final_averages = {}
        for pollutant, values in pollutant_values.items():
            final_averages[pollutant] = {
                "Average": np.mean(values) if values else None,
                "Unit": pollutant_units[pollutant],
            }

        return final_averages, city_name, locality_name

    if location_id is not None and OPENAQ_API_KEY:
        pollutant_averages, city_name, locality_name = fetch_pollutant_data(OPENAQ_API_KEY, location_id)

        if city_name or locality_name:
            st.write(f"City: {city_name} | Locality: {locality_name}")

        st.markdown(f"### Air Quality Data for **{city_choice}**")

        valid_pollutants = {k: v for k, v in pollutant_averages.items() if v['Average'] is not None}
        if valid_pollutants:
            cols = st.columns(len(valid_pollutants))
            for idx, (pollutant, data) in enumerate(valid_pollutants.items()):
                avg = data['Average']
                unit = data['Unit'] or ""
                with cols[idx]:
                    st.metric(
                        label=pollutant.upper(),
                        value=f"{avg:.2f} {unit}",
                        help=f"Average {pollutant.upper()} in {city_choice}",
                    )
        else:
            st.info("No pollutant data available for this city.")
    elif location_id is None:
        st.warning("No OpenAQ location found for this city.")