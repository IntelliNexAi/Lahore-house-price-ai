import streamlit as st
import pandas as pd
import pickle
import numpy as np

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Lahore AI Prop-Tech Executive",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. Advanced Professional Styling (CSS) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
        background-color: #F8FAFC;
    }

    /* --- SIDEBAR FIX: High Contrast Inputs --- */
    [data-testid="stSidebar"] {
        background-color: #0F172A;
    }
    
    /* Force Sidebar Text to White */
    [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label {
        color: white !important;
    }

    /* FIX: Make Input Boxes visible against dark background */
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"], 
    [data-testid="stSidebar"] .stNumberInput div[data-baseweb="input"],
    [data-testid="stSidebar"] .stTextInput input {
        background-color: #1E293B !important; /* Darker blue background for boxes */
        color: #10B981 !important; /* Emerald Green text for values */
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }

    /* FIX: Dropdown Menu Item Colors */
    div[data-baseweb="popover"] ul {
        background-color: #ffffff !important;
        color: #0F172A !important;
    }

    /* Metric Cards */
    .metric-box {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border: 1px solid #E2E8F0;
        text-align: center;
    }
    .metric-label { color: #64748B; font-size: 14px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
    .metric-value { color: #1E293B; font-size: 24px; font-weight: 800; }

    /* Main Result Card */
    .result-card {
        background: linear-gradient(135deg, #1E293B 0%, #334155 100%);
        color: white;
        padding: 40px;
        border-radius: 24px;
        text-align: center;
        box-shadow: 0 20px 40px rgba(0,0,0,0.2);
        margin: 20px 0;
    }
    .result-price {
        font-size: 56px;
        font-weight: 800;
        color: #10B981;
        margin: 10px 0;
    }
    
    .stButton>button {
        background: #10B981 !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 15px !important;
        font-weight: 700 !important;
        width: 100%;
        border: none !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. Asset Loading ---
@st.cache_resource
def load_assets():
    try:
        with open('house_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('label_encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
        return model, encoder
    except:
        return None, None

model, le = load_assets()

if not model:
    st.error("Model assets not detected. Ensure .pkl files are in the directory.")
    st.stop()

# --- 4. Sidebar Controls (Improved Visuals) ---
with st.sidebar:
    st.markdown("<h1 style='color: #10B981;'>🎛️ Analysis Engine</h1>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.header("📍 Geography")
    location = st.selectbox("Society/Area", sorted(le.classes_))
    
    st.header("📏 Dimensions")
    u1, u2 = st.columns(2)
    with u1: 
        unit = st.selectbox("Unit", ["Marla", "Kanal"])
    with u2: 
        size = st.number_input("Value", min_value=1.0, value=5.0, step=0.5)

    st.header("🏗️ Specs")
    beds = st.slider("Bedrooms", 1, 10, 3)
    baths = st.slider("Bathrooms", 1, 10, 3)
    year = st.slider("Built Year", 1995, 2026, 2024)

    st.header("✨ Premium Features")
    furnished = st.toggle("Fully Furnished")
    gym = st.toggle("Home Gym")
    pool = st.toggle("Swimming Pool")
    garden = st.toggle("Garden (Visual Only)")
    
    st.markdown("---")
    predict_btn = st.button("RUN VALUATION AI")

# --- 5. Main Canvas ---
st.markdown("""
    <div style="padding: 20px 0;">
        <h1 style="color: #0F172A; font-size: 40px; font-weight: 800; margin-bottom: 0;">Lahore Prop-Tech Intelligence</h1>
        <p style="color: #64748B; font-size: 18px;">Executive Valuation Protocol v2.5 (High-Contrast Edition)</p>
    </div>
    """, unsafe_allow_html=True)

if predict_btn:
    area_sqft = size * 4500 if unit == "Kanal" else size * 225
    loc_enc = le.transform([location])[0]
    
    # Model Input
    input_df = pd.DataFrame([[
        area_sqft, beds, baths, loc_enc, year, 
        int(furnished), int(gym), int(pool)
    ]], columns=['Area_SqFt', 'Bedrooms', 'Bathrooms', 'Location_Encoded', 'Built Year', 'Furnished', 'Gym', 'Swimming Pool'])

    price = model.predict(input_df)[0]

    # Display Result
    st.markdown(f"""
        <div class="result-card">
            <div style="text-transform: uppercase; letter-spacing: 2px; font-size: 14px; opacity: 0.7;">Fair Market Estimate</div>
            <div class="result-price">PKR {price:,.0f}</div>
            <div class="result-crore">{price/10_000_000:.2f} Crore PKR</div>
        </div>
        """, unsafe_allow_html=True)

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-box"><div class="metric-label">Unit Price</div><div class="metric-value">Rs. {int(price/area_sqft):,}</div><small>/sq.ft</small></div>', unsafe_allow_html=True)
    with c2:
        tier = "Luxury" if price > 40000000 else "Standard"
        st.markdown(f'<div class="metric-box"><div class="metric-label">Market Tier</div><div class="metric-value">{tier}</div><small>Rating</small></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-box"><div class="metric-label">Area (Net)</div><div class="metric-value">{area_sqft:,}</div><small>Total Sq.Ft</small></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-box"><div class="metric-label">Liquidity</div><div class="metric-value">High</div><small>Demand</small></div>', unsafe_allow_html=True)

else:
    st.image("https://images.unsplash.com/photo-1512917774080-9991f1c4c750?auto=format&fit=crop&w=1400&q=80", use_container_width=True)
    st.info("👈 Use the Analysis Engine on the left. Input fields are now highlighted in Emerald Green for better visibility.")