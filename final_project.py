import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import plotly.express as px
import plotly.io as pio 
import pycountry

pio.renderers.default = "browser"

GTD_FILE = "globalterrorismdb_0522dist.xlsx"
gtd = pd.read_excel(GTD_FILE)

cols = [
    "iyear", "country_txt", "region_txt",
    "attacktype1_txt", "targtype1_txt",
    "nkill", "nwound"
]
gtd_subset = gtd[cols].copy()

# clean common GTD sentinel missing values
for c in ["nkill", "nwound"]:
    gtd_subset[c] = gtd_subset[c].replace([-99, -9, -1], np.nan)

# aggregate incidents by country-year
gtd_counts = (
    gtd_subset
    .groupby(["iyear", "country_txt"], dropna=False)
    .size()
    .reset_index(name="incidents")
)

# pull World Bank GDP per capita (API)
indicator = "NY.GDP.PCAP.CD"  
url = f"https://api.worldbank.org/v2/country/all/indicator/{indicator}?format=json&per_page=20000"

r = requests.get(url, timeout=60)
r.raise_for_status()
wb_records = r.json()[1]

# normalize nested JSON
wb = pd.json_normalize(wb_records)

# keep and rename fields
wb = wb.rename(columns={
    "date": "iyear",
    "value": "gdp_per_capita",
    "country.value": "country_name",
    "countryiso3code": "iso3"
})

wb = wb[["country_name", "iso3", "iyear", "gdp_per_capita"]].copy()

# fix types
wb["iyear"] = pd.to_numeric(wb["iyear"], errors="coerce").astype("Int64")
wb["gdp_per_capita"] = pd.to_numeric(wb["gdp_per_capita"], errors="coerce")

# drop aggregates / bad rows
wb = wb.dropna(subset=["iyear", "gdp_per_capita", "country_name", "iso3"])
wb = wb[wb["iso3"] != ""]

# Create ISO3 for GTD countries
def add_iso3_from_country_name(df, country_col="country_txt"):
    df = df.copy()

    overrides = {
        "United States": "USA",
        "Russia": "RUS",
        "Iran": "IRN",
        "Syria": "SYR",
        "Venezuela": "VEN",
        "Bolivia": "BOL",
        "Tanzania": "TZA",
        "Vietnam": "VNM",
        "Laos": "LAO",
        "Congo, Democratic Republic of the": "COD",
        "Congo, Republic of the": "COG",
        "Cote d'Ivoire": "CIV",
        "Ivory Coast": "CIV",
        "Myanmar": "MMR",
        "North Macedonia": "MKD",
        "South Korea": "KOR",
        "North Korea": "PRK",
        "West Bank and Gaza Strip": np.nan, 
        "Kosovo": "XKX",  #
    }

    def to_iso3(name):
        if pd.isna(name):
            return np.nan
        if name in overrides:
            return overrides[name]
        try:
            c = pycountry.countries.lookup(name)
            return getattr(c, "alpha_3", np.nan)
        except Exception:
            return np.nan

    df["iso3"] = df[country_col].apply(to_iso3)
    return df

gtd_counts_iso = add_iso3_from_country_name(gtd_counts, "country_txt")
gtd = add_iso3_from_country_name(gtd)

merged = pd.merge(
    gtd_counts_iso.dropna(subset=["iso3"]),
    wb,
    on=["iyear", "iso3"],
    how="inner"
)

print("GTD counts shape:", gtd_counts.shape)
print("WB shape:", wb.shape)
print("Merged shape:", merged.shape)

print("\nMerged describe (incidents, gdp_per_capita):")
print(merged[["incidents", "gdp_per_capita"]].describe())

print("\nMerged missing values:")
print(merged[["incidents", "gdp_per_capita"]].isnull().sum())

# overall dataset size
print(gtd_subset.shape)

# descriptive statistics for casualties
print(gtd_subset[["nkill", "nwound"]].describe())

# incident counts
total_incidents = len(gtd_subset)
countries = gtd_subset["country_txt"].nunique()
regions = gtd_subset["region_txt"].nunique()

print(total_incidents, countries, regions)

# incidents by country
country_counts = (
    gtd_subset.groupby("country_txt")
    .size()
    .sort_values(ascending=False)
)

print(country_counts.head(10))

# incidents by region
region_counts = (
    gtd_subset.groupby("region_txt")
    .size()
    .sort_values(ascending=False)
)

print(region_counts)

# distribution of casualties
# replace missing with 0 for distribution analysis
casualties = gtd_subset[["nkill", "nwound"]].fillna(0)

casualties.describe(percentiles=[0.5, 0.75, 0.9, 0.95])

# clean years
gtd["iyear"] = pd.to_numeric(gtd["iyear"], errors="coerce")
gtd = gtd[(gtd["iyear"] >= 1970) & (gtd["iyear"] <= 2022)]

# Top 10 countries by total incidents
top_countries = (
    gtd.groupby("country_txt")
    .size()
    .sort_values(ascending=False)
    .head(10)
    .index
)

country_year = (
    gtd[gtd["country_txt"].isin(top_countries)]
    .groupby(["iyear", "country_txt"])
    .size()
    .reset_index(name="incidents")
)

fig1 = px.line(
    country_year,
    x="iyear",
    y="incidents",
    color="country_txt",
    title="Terrorism Incidents Over Time (Top 10 Countries)",
    labels={"iyear": "Year", "incidents": "Number of Incidents"}
)

fig1.show()

#  gdp per capita vs. terrorism incidents
merged_anim = merged.copy()
merged_anim["iyear_str"] = merged_anim["iyear"].astype(int).astype(str)

fig2 = px.scatter(
    merged_anim,
    x="gdp_per_capita",
    y="incidents",
    hover_name="country_txt",
    animation_frame="iyear_str",
    log_x=True,
    title="GDP per Capita vs. Terrorism Incidents by Country-Year (1970–2021)",
    labels={
        "gdp_per_capita": "GDP per Capita (log scale)",
        "incidents": "Number of Terrorism Incidents"
    }
)

fig2.show()

# incidents by country over time
country_year_map = (
    gtd.dropna(subset=["iso3"])
       .groupby(["iyear", "iso3", "country_txt"])
       .size()
       .reset_index(name="incidents")
)
country_year_map["iyear"] = country_year_map["iyear"].astype(int).astype(str)

fig3 = px.choropleth(
    country_year_map,
    locations="iso3",
    locationmode="ISO-3",
    color="incidents",
    hover_name="country_txt",
    animation_frame="iyear",
    color_continuous_scale="Reds",
    title="Global Terrorism Incidents by Country and Year (1970–2021)"
)
fig3.update_layout(
    geo=dict(showframe=False, showcoastlines=True),
    coloraxis_colorbar=dict(title="Incidents")
)
fig3.show()

# lines by development group (temporal shift)
merged_group = merged.copy()
merged_group["gdp_group"] = pd.qcut(
    merged_group["gdp_per_capita"],
    q=3,
    labels=["Low GDP", "Middle GDP", "High GDP"]
)

gdp_group_year = (
    merged_group.groupby(["iyear", "gdp_group"])
    .agg(total_incidents=("incidents", "sum"))
    .reset_index()
)

fig4 = px.line(
    gdp_group_year,
    x="iyear",
    y="total_incidents",
    color="gdp_group",
    title="Total Terrorism Incidents Over Time by GDP Level (Terciles)",
    labels={"iyear": "Year", "total_incidents": "Total Incidents", "gdp_group": "GDP Level"}
)
fig4.show()

# attack types over time 
top_attack_types = (
    gtd["attacktype1_txt"]
    .value_counts()
    .head(8)
    .index
)

attack_year = (
    gtd[gtd["attacktype1_txt"].isin(top_attack_types)]
    .groupby(["iyear", "attacktype1_txt"])
    .size()
    .reset_index(name="incidents")
)

fig5 = px.bar(
    attack_year,
    x="iyear",
    y="incidents",
    color="attacktype1_txt",
    title="Terrorist Attack Types Over Time (Top 8 Types, 1970–2021)",
    labels={"iyear": "Year", "incidents": "Incidents", "attacktype1_txt": "Attack Type"}
)
fig5.show()
