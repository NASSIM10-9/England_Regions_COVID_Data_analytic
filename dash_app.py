import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# Set page configuration
st.set_page_config(page_title="England COVID-19 Dashboard", layout="wide")

# Load and preprocess data
@st.cache_data
def load_data():
    try:
        data = pd.read_csv('England_Regions_COVID_Dataset.csv')
        data['date'] = pd.to_datetime(data['date'])
        data['newCasesByPublishDate'].fillna(0, inplace=True)
        data['newDeaths28DaysByPublishDate'].fillna(0, inplace=True)
        population = {
            'South West': 5624696, 'North West': 7341196, 'London': 8961989,
            'East of England': 6236072, 'East Midlands': 4835928,
            'Yorkshire and The Humber': 5502969
        }
        data['Population'] = data['areaName'].map(population)
        data['Case_Incidence_Rate'] = (data['newCasesByPublishDate'] / data['Population']) * 100000
        weekly_trends = data.groupby(['areaName', pd.Grouper(key='date', freq='W')]).agg({
            'newCasesByPublishDate': 'sum',
            'newDeaths28DaysByPublishDate': 'sum',
            'Case_Incidence_Rate': 'mean'
        }).reset_index()
        weekly_trends = weekly_trends.rename(columns={'areaName': 'areaName_original'})
        all_regions = weekly_trends['areaName_original'].unique()
        all_weeks = pd.date_range(start=weekly_trends['date'].min(), end=weekly_trends['date'].max(), freq='W')
        all_combinations = pd.MultiIndex.from_product([all_regions, all_weeks], names=['areaName_original', 'date'])
        weekly_trends = weekly_trends.set_index(['areaName_original', 'date']).reindex(all_combinations).reset_index()
        weekly_trends.fillna({'newCasesByPublishDate': 0, 'newDeaths28DaysByPublishDate': 0, 'Case_Incidence_Rate': 0}, inplace=True)
        return weekly_trends
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

# Load data
weekly_trends = load_data()

if weekly_trends.empty:
    st.error("No data available. Please check the dataset file.")
    st.stop()

# Color map for vibrant visualizations
color_map = {
    'South West': '#1f77b4', 'North West': '#ff7f0e', 'London': '#2ca02c',
    'East of England': '#d62728', 'East Midlands': '#9467bd', 'Yorkshire and The Humber': '#8c564b'
}

# Dashboard title
st.title("England COVID-19 Dashboard")

# Sidebar filters
st.sidebar.header("Filters")
region = st.sidebar.selectbox("Select Region", weekly_trends['areaName_original'].unique())
date_range = st.sidebar.date_input("Select Date Range", 
                                   [weekly_trends['date'].min(), weekly_trends['date'].max()],
                                   key="date_range")

# Handle date range filtering
if len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered_df = weekly_trends[
        (weekly_trends['areaName_original'] == region) & 
        (weekly_trends['date'].between(start_date, end_date))
    ]
else:
    st.warning("Please select a valid date range to view filtered trends.")
    filtered_df = weekly_trends[weekly_trends['areaName_original'] == region]

# Visualizations
st.subheader("Weekly Cases by Region")
fig1 = px.line(weekly_trends, x='date', y='newCasesByPublishDate', color='areaName_original',
               title='Weekly COVID-19 Cases by Region', color_discrete_map=color_map)
fig1.update_layout(xaxis_title='Date', yaxis_title='New Cases', template='plotly_white')
st.plotly_chart(fig1, use_container_width=True)

st.subheader("Case Incidence Rate Distribution")
q1, q3 = weekly_trends['Case_Incidence_Rate'].quantile([0.25, 0.75])
iqr = q3 - q1
y_min = max(weekly_trends['Case_Incidence_Rate'].min(), q1 - 1.5 * iqr)
y_max = min(weekly_trends['Case_Incidence_Rate'].max(), q3 + 1.5 * iqr)
fig2 = px.violin(weekly_trends, x='areaName_original', y='Case_Incidence_Rate',
                 color='areaName_original', box=True, points=False,
                 title='Distribution of Weekly Case Incidence Rate by Region',
                 color_discrete_map=color_map)
fig2.update_layout(xaxis_title='Region', yaxis_title='Case Incidence Rate (per 100,000)',
                   yaxis=dict(range=[y_min, y_max]), template='plotly_white', showlegend=False)
st.plotly_chart(fig2, use_container_width=True)

st.subheader(f"Cases and Deaths in {region}")
if not filtered_df.empty:
    fig3 = px.line(filtered_df, x='date', y=['newCasesByPublishDate', 'newDeaths28DaysByPublishDate'],
                   title=f'COVID-19 Trends in {region}', color_discrete_map=color_map)
    fig3.update_layout(xaxis_title='Date', yaxis_title='Count', template='plotly_white')
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info(f"No data available for {region} in the selected date range.")

# Recommendations
st.header("Recommandations")
st.markdown("""
- **Surveillance ciblée** : Renforcer les tests et la surveillance dans les régions à forte incidence, comme le **North West**, qui a atteint un pic de ~326 cas pour 100,000 habitants en décembre 2021 (visualisé dans le graphique temporel et la distribution en violon). Prioriser les régions avec une variabilité élevée (par ex., North West, London) pour détecter rapidement les vagues émergentes.
- **Intégration des données** : Intégrer les données d’hospitalisation et d’admissions en soins intensifs de l’**UKHSA** (disponibles sur data.gov.uk) pour corréler les pics de cas (par ex., North West en décembre 2021) avec la pression hospitalière. Cela améliorera les modèles prédictifs pour anticiper les besoins en lits et en ressources médicales.
- **Communication publique** : Utiliser ce tableau de bord interactif pour communiquer les tendances régionales (par ex., vagues Omicron visualisées dans le graphique temporel) et promouvoir les campagnes de vaccination, notamment les doses de rappel, dans les régions à forte incidence comme le **North West** and **London**. Inclure des alertes visuelles pour signaler les seuils critiques (par ex., >200 cas pour 100,000 habitants).
- **Allocation des ressources** : Optimiser l’allocation des ressources en utilisant une carte thermique (à implémenter) pour identifier les périodes et régions à risque élevé simultanées (par ex., décembre 2021 pour North West et London). Cela permet de prioriser les déploiements de personnel médical et de matériel de test.
""")