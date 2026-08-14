# ui/app_ui.py
import streamlit as st
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# -------------------------------
# Configuration
# -------------------------------
API_URL = "http://localhost:8000/pn/predict_full"  # Adjust if your server runs elsewhere

st.set_page_config(page_title="PN-Junction PINN Digital Twin", layout="wide")
st.title("PN-Junction Digital Twin")
st.markdown("Interactive visualisation of potential, carrier concentrations, and electric field.")

# -------------------------------
# Sidebar controls
# -------------------------------
st.sidebar.header("Grid parameters")
x_min = st.sidebar.number_input("x_min (m)", value=0.0, format="%.1e")
x_max = st.sidebar.number_input("x_max (m)", value=1e-6, format="%.1e")
num_points = st.sidebar.slider("Number of points", min_value=50, max_value=1000, value=200, step=10)

# Optional: allow manual entry of x list (advanced)
use_manual_x = st.sidebar.checkbox("Specify custom x points (comma separated)", value=False)
manual_x_str = ""
if use_manual_x:
    manual_x_str = st.sidebar.text_input("x values (m), separated by commas", "0, 2e-7, 5e-7, 8e-7, 1e-6")
    # parse to list of floats
    try:
        x_list = [float(v.strip()) for v in manual_x_str.split(",") if v.strip()]
    except:
        st.sidebar.error("Invalid numbers. Using grid instead.")
        use_manual_x = False

# -------------------------------
# Prediction button
# -------------------------------
if st.sidebar.button("Run prediction"):
    # Build request payload
    if use_manual_x and manual_x_str:
        payload = {"x": x_list}
    else:
        payload = {
            "x_min": x_min,
            "x_max": x_max,
            "num_points": num_points
        }

    with st.spinner("Calling model..."):
        try:
            response = requests.post(API_URL, json=payload)
            if response.status_code == 200:
                data = response.json()
                x = np.array(data["x"])
                phi = np.array(data["phi"])
                n = np.array(data["n"])
                p = np.array(data["p"])
                E = np.array(data["E"])

                # Store in session state for plotting
                st.session_state["data"] = {
                    "x": x, "phi": phi, "n": n, "p": p, "E": E
                }
                st.session_state["error"] = None
            else:
                st.session_state["error"] = f"API error {response.status_code}: {response.text}"
                st.session_state["data"] = None
        except requests.exceptions.ConnectionError:
            st.session_state["error"] = "Cannot connect to FastAPI server. Is it running?"
            st.session_state["data"] = None
        except Exception as e:
            st.session_state["error"] = str(e)
            st.session_state["data"] = None

# -------------------------------
# Display results
# -------------------------------
if "data" in st.session_state and st.session_state["data"] is not None:
    data = st.session_state["data"]
    x = data["x"]
    phi = data["phi"]
    n = data["n"]
    p = data["p"]
    E = data["E"]

    # Create subplots: 2 rows, 2 columns
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Potential φ(x)", "Electron concentration n(x)",
                        "Hole concentration p(x)", "Electric field E(x)"),
        shared_xaxes=True,
        vertical_spacing=0.1
    )

    # φ
    fig.add_trace(go.Scatter(x=x, y=phi, mode='lines', name='φ', line=dict(color='blue')), row=1, col=1)
    # n
    fig.add_trace(go.Scatter(x=x, y=n, mode='lines', name='n', line=dict(color='green')), row=1, col=2)
    # p
    fig.add_trace(go.Scatter(x=x, y=p, mode='lines', name='p', line=dict(color='red')), row=2, col=1)
    # E
    fig.add_trace(go.Scatter(x=x, y=E, mode='lines', name='E', line=dict(color='orange')), row=2, col=2)

    # Update axes labels
    fig.update_xaxes(title_text="x (m)", row=2, col=1)
    fig.update_xaxes(title_text="x (m)", row=2, col=2)
    fig.update_yaxes(title_text="φ (V)", row=1, col=1)
    fig.update_yaxes(title_text="n (cm⁻³)", row=1, col=2)
    fig.update_yaxes(title_text="p (cm⁻³)", row=2, col=1)
    fig.update_yaxes(title_text="E (V/m)", row=2, col=2)

    # Show figure
    st.plotly_chart(fig, use_container_width=True)

    # Also display raw data table (optional)
    with st.expander("Show raw data"):
        st.dataframe({"x (m)": x, "φ (V)": phi, "n (cm⁻³)": n, "p (cm⁻³)": p, "E (V/m)": E})

elif "error" in st.session_state and st.session_state["error"] is not None:
    st.error(st.session_state["error"])
else:
    st.info("Adjust parameters in the sidebar and click 'Run prediction'.")

# -------------------------------
# Footer
# -------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Trained PINN model for equilibrium PN junction (NA=ND=1e16 cm⁻³, Vbi=0.7V).")