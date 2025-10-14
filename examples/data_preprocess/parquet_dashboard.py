import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Parquet Dashboard", layout="wide")
st.title("Parquet File Dashboard")


st.write("You can either upload a parquet file or provide its path below.")
uploaded_file = st.file_uploader("Upload a parquet file", type=["parquet"])
parquet_path = st.text_input("Or enter the path to a parquet file:")

df = None
if parquet_path:
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    else:
        st.error(f"File not found: {parquet_path}")
elif uploaded_file:
    df = pd.read_parquet(uploaded_file)

if df is not None:
    st.write(f"Loaded {len(df)} rows.")
    st.dataframe(df)
    st.write("Column summary:")
    st.write(df.describe(include='all'))
    st.write("Column names:", df.columns.tolist())
    st.write("First 10 rows:")
    st.write(df.head(10))
else:
    st.info("Please upload a parquet file or enter a valid path to view its contents.")

# Optionally, allow user to select columns to view
# st.multiselect("Select columns to display", options=df.columns.tolist())
