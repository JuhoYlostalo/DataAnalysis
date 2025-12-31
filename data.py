import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import folium
from streamlit_folium import st_folium
from math import radians, cos, sin, asin, sqrt

st.set_page_config(page_title="Päivän liikunta", layout="wide")
st.title("Päivän liikunta")

@st.cache_data
def load_acceleration_data():
    df = pd.read_csv('./My Experiment2/Linear Acceleration.csv')
    start = df["Time (s)"].min() + 30
    end = df["Time (s)"].max() - 60
    df = df[(df["Time (s)"] >= start) & (df["Time (s)"] <= end)]
    return df

@st.cache_data
def load_location_data():
    df = pd.read_csv('./My Experiment2/Location.csv')
    start = df["Time (s)"].min() + 30
    end = df["Time (s)"].max() - 60
    df = df[(df["Time (s)"] >= start) & (df["Time (s)"] <= end)]
    df = df[df['Horizontal Accuracy (m)'] < 10.5]
    df = df.reset_index(drop=True)
    return df

def butter_lowpass_filter(data, cutoff, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y

def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371
    return c * r

accel_df = load_acceleration_data()
location_df = load_location_data()

data = accel_df['Linear Acceleration y (m/s^2)']
T_tot = accel_df['Time (s)'].max()
n = len(accel_df['Time (s)'])
fs = n / T_tot
nyq = fs / 2
order = 3
cutoff = 1 / 0.5

data_filt = butter_lowpass_filter(data, cutoff, nyq, order)

jaksot = 0
for i in range(n - 1):
    if data_filt[i] / data_filt[i - 1] < 0:
        jaksot = jaksot + 1 / 2

signal = accel_df['Linear Acceleration y (m/s^2)']
t = accel_df['Time (s)']
N = len(signal)
dt = np.max(t) / N

fourier = np.fft.fft(signal, N)
psd = fourier * np.conj(fourier) / N
freq = np.fft.fftfreq(N, dt)
L = np.arange(1, int(N/2))

f_max = freq[L][psd[L] == np.max(psd[L])][0]
T = 1 / f_max
steps = f_max * np.max(t)

#Kiihtyvyys analyysi
tab1, tab2, tab3, tab4 = st.tabs(["Kiihtyvyys analyysi", "Tehospektri", "Kartta", "Tiivistelmä"])

with tab1:
    st.header("Kiihtyvyys analyysi")
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(accel_df["Time (s)"], data_filt, label="Suodatettu data", color='blue')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(30, 120)
    ax.set_xlabel("Aika [a]")
    ax.set_ylabel("Suodatettu data y (m/s²)")
    ax.legend()
    st.pyplot(fig)
    
    st.metric("Askelmäärä (Suodatettu)", f"{jaksot:.0f}")

#FFT
with tab2:
    st.header("Tehospektri")
    
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(freq[L], psd[L].real, color='green')
    ax.set_xlabel('Taajuus [Hz]')
    ax.set_ylabel('Teho')
    ax.set_xlim([0, 10])
    ax.set_ylim([0, 600])
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    col1, = st.columns(1)

    with col1:
        st.metric("Aslkelmäärä (Fourier)", f"{steps:.0f}")

#Kartta
with tab3:
    st.header("Kartta")
    
    lat1 = location_df['Latitude (°)'].mean()
    long1 = location_df['Longitude (°)'].mean()
    
    my_map = folium.Map(location=[lat1, long1], zoom_start=15)
    folium.PolyLine(location_df[['Latitude (°)', 'Longitude (°)']].values, 
                    color='red', weight=3).add_to(my_map)
    
    st_folium(my_map, width=1000, height=600)

#Tiivistelmä
with tab4:
    st.header("Tiivistelmä")
    
    location_df['Distance_calc'] = np.zeros(len(location_df))
    
    for i in range(len(location_df) - 1):
        lon1 = location_df['Longitude (°)'][i]
        lon2 = location_df['Longitude (°)'][i + 1]
        lat1 = location_df['Latitude (°)'][i]
        lat2 = location_df['Latitude (°)'][i + 1]
        location_df.loc[i + 1, 'Distance_calc'] = haversine(lon1, lat1, lon2, lat2)
    
    location_df['total_distance'] = location_df['Distance_calc'].cumsum()
    
    total_distance_km = location_df["total_distance"].iloc[-1]
    total_distance_m = total_distance_km * 1000
    total_time_s = location_df["Time (s)"].iloc[-1] - location_df["Time (s)"].iloc[0]
    avgSpeed_ms = (total_distance_km * 1000) / total_time_s
    step_length_m = total_distance_m / steps
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Kokonaismatka", f"{total_distance_km:.2f} km")
    
    with col2:
        st.metric("Keskinopeus", f"{avgSpeed_ms:.2f} m/s")
    
    with col3:
        st.metric("Askelpituus", f"{step_length_m:.2f} m")
    
    st.divider()
    
    col4, col5 = st.columns(2)
    
    with col4:
        st.metric("Askelmäärä (Suodatettu)", f"{jaksot:.0f}")
    
    with col5:
        st.metric("Askelmäärä (Fourier)", f"{steps:.0f}")
