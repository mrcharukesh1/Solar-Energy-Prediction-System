import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
import numpy as np

# =========================
# PAGE CONFIG (LIGHT + CLEAN)
# =========================
st.set_page_config(page_title="Solar Energy Dashboard", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
h1, h2, h3 {color: #1f2937;}
</style>
""", unsafe_allow_html=True)

st.title("🌞 Solar Energy Management Dashboard")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/df_rl.csv")

# =========================
# MODEL
# =========================
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.net(x)

model = DQN(5, 4)
model.load_state_dict(torch.load("models/dqn_model.pth", map_location="cpu"))
model.eval()

# =========================
# SESSION STATE
# =========================
if "index" not in st.session_state:
    st.session_state.index = 0

if "battery" not in st.session_state:
    st.session_state.battery = 0

if "profit" not in st.session_state:
    st.session_state.profit = 0

if "actions" not in st.session_state:
    st.session_state.actions = {"Store":0, "Use":0, "Sell":0, "Wait":0}

if "errors" not in st.session_state:
    st.session_state.errors = []

# =========================
# PRICE FUNCTION
# =========================
def get_price(hour):
    if 18 <= hour <= 22:
        return 1.5
    elif 10 <= hour <= 17:
        return 1.0
    else:
        return 0.5

# =========================
# RL ACTION
# =========================
def get_action(row, battery):

    state = np.array([
        row["solar_prediction"] / 1000,
        row["T2M"] / 50,
        row["WS10M"] / 20,
        row["RH2M"] / 100,
        battery / 1000
    ], dtype=np.float32)

    state = torch.FloatTensor(state)

    with torch.no_grad():
        action = torch.argmax(model(state)).item()

    return ["Store", "Use", "Sell", "Wait"][action]

# =========================
# EXPLANATION
# =========================
def explain(action, price, solar):
    if action == "Sell":
        return "High price → selling energy for profit"
    elif action == "Store":
        return "Energy available → storing for future use"
    elif action == "Use":
        return "Using stored energy to meet demand"
    else:
        return "Waiting for better conditions"

# =========================
# CURRENT DATA
# =========================
row = df.iloc[st.session_state.index]
solar = row["solar_prediction"]
price = get_price(row["hour"])

action = get_action(row, st.session_state.battery)

# =========================
# UPDATE SYSTEM
# =========================
if action == "Store":
    st.session_state.battery += solar * 100

elif action == "Use":
    used = min(st.session_state.battery, solar * 100)
    st.session_state.battery -= used

elif action == "Sell":
    sold = min(st.session_state.battery, solar * 100)
    st.session_state.battery -= sold
    st.session_state.profit += sold * price

st.session_state.battery = max(0, min(1000, st.session_state.battery))

# Track action
st.session_state.actions[action] += 1

# =========================
# METRICS
# =========================
col1, col2, col3 = st.columns(3)

col1.metric("Solar Prediction", f"{solar:.2f}")
col2.metric("Battery Level", f"{st.session_state.battery:.2f}")
col3.metric("Total Profit", f"{st.session_state.profit:.2f}")

st.divider()

# =========================
# DECISION PANEL
# =========================
colA, colB = st.columns(2)

with colA:
    st.subheader("AI Decision")
    st.success(action)
    st.caption(explain(action, price, solar))

with colB:
    st.subheader("Market Price")
    st.write(f"{price}")

st.divider()

# =========================
# MODEL VALIDATION
# =========================
st.subheader("Prediction Validation")

error = abs(row["solar"] - solar)
st.session_state.errors.append(error)

colX, colY, colZ = st.columns(3)

colX.metric("Actual", f"{row['solar']:.2f}")
colY.metric("Predicted", f"{solar:.2f}")
colZ.metric("Error", f"{error:.4f}")

# =========================
# COMPARISON (IMPORTANT)
# =========================
st.subheader("Performance Comparison")

baseline_profit = -7172  # your actual baseline

colP, colQ = st.columns(2)

colP.metric("RL Strategy", f"{st.session_state.profit:.2f}")
colQ.metric("Baseline Strategy", f"{baseline_profit:.2f}")

st.divider()

# =========================
# CONTROLS
# =========================
col1, col2 = st.columns(2)

if col1.button("Next Step"):
    st.session_state.index += 1

if col2.button("Reset"):
    st.session_state.index = 0
    st.session_state.battery = 0
    st.session_state.profit = 0
    st.session_state.actions = {"Store":0, "Use":0, "Sell":0, "Wait":0}
    st.session_state.errors = []

# =========================
# GRAPHS
# =========================
st.subheader("Solar Prediction Over Time")
st.line_chart(df["solar_prediction"][:st.session_state.index + 1])

st.subheader("Action Distribution")
st.bar_chart(st.session_state.actions)

st.subheader("Prediction Error Trend")
st.line_chart(st.session_state.errors)