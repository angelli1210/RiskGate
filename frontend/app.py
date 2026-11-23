import os

import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.title("RiskGate")
try:
    st.json(requests.get(f"{BACKEND_URL}/health", timeout=3).json())
except requests.RequestException as e:
    st.error(f"Backend not reachable at {BACKEND_URL}: {e}")
