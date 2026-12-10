
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Shopper Spectrum | Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# PREMIUM UI STYLING
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --ivory: #F7F5F0;
    --paper: #FFFEFC;
    --ink: #292622;
    --muted: #89847C;
    --wine: #824B56;
    --wine-light: #F1E6E7;
    --line: #E9E5DD;
}

.stApp {
    background: var(--ivory);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: var(--ink) !important;
    font-family: 'Playfair Display', serif !important;
}

p, label, li {
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #292622;
    border-right: 1px solid #3A3530;
}

[data-testid="stSidebar"] * {
    color: #F7F5F0 !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 9px 12px;
    border-radius: 8px;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #C5BDB4 !important;
}

[data-testid="stMetric"] {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: 0 4px 16px rgba(41,38,34,0.035);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.83rem !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: var(--ink) !important;
    font-family: 'Playfair Display', serif;
}

div.stButton > button {
    background: var(--wine);
    color: white;
    border: 1px solid var(--wine);
    border-radius: 9px;
    padding: 0.65rem 1.3rem;
    font-weight: 600;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: #693B45;
    border-color: #693B45;
    color: white;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: var(--paper);
    border-color: var(--line);
    border-radius: 9px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
}

.stTabs [data-baseweb="tab"] {
    color: var(--muted);
}

hr {
    border-color: var(--line);
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}

.ss-eyebrow {
    color: var(--wine);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.ss-hero {
    background: #292622;
    border-radius: 18px;
    padding: 38px 42px;
    color: #F7F5F0;
    margin-bottom: 28px;
}

.ss-hero h1 {
    color: #FFFEFC !important;
    font-size: 2.7rem;
    margin: 0 0 8px 0;
}

.ss-hero p {
    color: #D1C8BE;
    margin: 0;
    font-size: 1rem;
}

.ss-hero-tag {
    display: inline-block;
    color: #E8C9CE;
    border: 1px solid #76545A;
    padding: 6px 12px;
    border-radius: 30px;
    font-size: 0.72rem;
    letter-spacing: 1px;
    margin-bottom: 20px;
}

.ss-card {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 23px;
    height: 100%;
}

.ss-card-label {
    color: var(--muted);
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.ss-card-value {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 600;
    color: var(--ink);
    margin-top: 10px;
}

.ss-card-note {
    color: var(--muted);
    font-size: 0.78rem;
    margin-top: 5px;
}

.ss-section {
    font-family: 'Playfair Display', serif;
    font-size: 1.55rem;
    color: var(--ink);
    margin-top: 28px;
    margin-bottom: 14px;
}

.ss-result {
    background: var(--wine-light);
    border: 1px solid #E4CED1;
    border-radius: 14px;
    padding: 24px;
    margin: 14px 0;
}

.ss-result-title {
    color: var(--wine);
    font-family: 'Playfair Display', serif;
    font-size: 1.7rem;
    font-weight: 600;
}

.ss-footer {
    color: var(--muted);
    font-size: 0.76rem;
    border-top: 1px solid var(--line);
    padding-top: 18px;
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODELS AND DATA
# ==========================================

@st.cache_resource
def load_models():
    return joblib.load(BASE_DIR / "shopper_spectrum_models.pkl")


@st.cache_data
def load_dashboard_data():
    profile = pd.read_csv(BASE_DIR / "customer_segment_profile.csv")
    revenue = pd.read_csv(BASE_DIR / "revenue_contribution.csv")
    return profile, revenue


models = load_models()

scaler = models["scaler"]
kmeans_model = models["kmeans_model"]
cluster_labels = models["cluster_labels"]
product_knn = models["product_knn"]
product_codes = models["product_codes"]
product_lookup = models["product_lookup"]
product_sparse = models["product_customer_sparse"]

profile, revenue = load_dashboard_data()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 18px 4px 28px 4px;">
        <div style="font-size: 2rem;">✦</div>
        <div style="font-family: 'Playfair Display', serif;
                    font-size: 1.55rem; font-weight: 600;">
            Shopper Spectrum
        </div>
        <div style="font-size: 0.7rem; color: #C5BDB4;
                    letter-spacing: 2px; margin-top: 5px;">
            CUSTOMER INTELLIGENCE
        </div>
    </div>
    <div style="border-top: 1px solid #49433D;
                margin-bottom: 22px;"></div>
    """, unsafe_allow_html=True)

    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Customer Segmentation",
            "Product Recommendations"
        ],
        label_visibility="collapsed"
    )

    st.markdown("""
    <div style="position: relative; margin-top: 90px;
                border-top: 1px solid #49433D; padding-top: 20px;">
        <div style="color: #E8C9CE; font-size: 0.7rem;
                    letter-spacing: 1.5px;">POWERED BY MACHINE LEARNING</div>
        <div style="color: #C5BDB4; font-size: 0.78rem;
                    margin-top: 8px;">RFM Analytics · K-Means · Collaborative Filtering</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="ss-hero">
        <div class="ss-hero-tag">ECOMMERCE ANALYTICS PLATFORM</div>
        <h1>Understand your customers.</h1>
        <p>Discover purchasing behaviour, identify valuable segments
        and create smarter product recommendations.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="ss-eyebrow">AT A GLANCE</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="ss-card">
            <div class="ss-card-label">Total Customers</div>
            <div class="ss-card-value">4,338</div>
            <div class="ss-card-note">Unique customers analysed</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="ss-card">
            <div class="ss-card-label">Product Catalogue</div>
            <div class="ss-card-value">3,665</div>
            <div class="ss-card-note">Distinct products analysed</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="ss-card">
            <div class="ss-card-label">Customer Segments</div>
            <div class="ss-card-value">03</div>
            <div class="ss-card-note">K-Means customer clusters</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="ss-section">The intelligence behind the platform</div>',
                unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="ss-card">
            <div class="ss-eyebrow">01 · CUSTOMER ANALYTICS</div>
            <h3>RFM Segmentation</h3>
            <p style="color:#89847C;">
            Understand customers through Recency, Frequency and
            Monetary value. K-Means clustering identifies distinct
            behavioural groups.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="ss-card">
            <div class="ss-eyebrow">02 · PRODUCT DISCOVERY</div>
            <h3>Collaborative Filtering</h3>
            <p style="color:#89847C;">
            Discover products frequently purchased by similar
            customer groups using item-based similarity and
            cosine distance.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="ss-section">Customer segment overview</div>',
                unsafe_allow_html=True)

    st.caption("A summary of the three customer groups identified by the clustering model.")

    st.dataframe(profile, width="stretch", hide_index=True)

    st.markdown('<div class="ss-section">Revenue contribution</div>',
                unsafe_allow_html=True)

    st.caption("Revenue distribution across the identified customer clusters.")

    st.dataframe(revenue, width="stretch", hide_index=True)


# ==========================================
# CUSTOMER SEGMENTATION
# ==========================================

elif page == "Customer Segmentation":

    st.markdown('<div class="ss-eyebrow">CUSTOMER INTELLIGENCE · 01</div>',
                unsafe_allow_html=True)

    st.title("Customer Segmentation")

    st.write(
        "Explore customer behaviour by entering three RFM metrics. "
        "The trained K-Means model will identify the most suitable segment."
    )

    st.divider()

    st.markdown('<div class="ss-section">Customer profile</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (days)",
            min_value=0,
            value=30,
            help="Number of days since the customer's last purchase."
        )

    with col2:
        frequency = st.number_input(
            "Purchase frequency",
            min_value=1,
            value=5,
            help="Number of distinct invoices/orders."
        )

    with col3:
        monetary = st.number_input(
            "Monetary value",
            min_value=0.01,
            value=2500.0,
            step=100.0,
            help="Total customer spending."
        )

    st.markdown("")

    if st.button("Analyse customer profile", type="primary"):

        input_data = pd.DataFrame({
            "Recency": [recency],
            "Frequency_Log": [np.log1p(frequency)],
            "Monetary_Log": [np.log1p(monetary)]
        })

        scaled_input = scaler.transform(input_data)

        predicted_cluster = int(
            kmeans_model.predict(scaled_input)[0]
        )

        segment_name = cluster_labels[predicted_cluster]

        segment_descriptions = {
            0: (
                "High-value customers with recent purchases, "
                "high purchase frequency and high spending."
            ),
            1: (
                "At-risk customers with long purchase gaps, "
                "low frequency and relatively low spending."
            ),
            2: (
                "Regular or occasional customers with moderate "
                "purchase activity and spending."
            )
        }

        st.markdown('<div class="ss-section">Analysis result</div>',
                    unsafe_allow_html=True)

        st.markdown(f"""
        <div class="ss-result">
            <div class="ss-eyebrow">PREDICTED CUSTOMER SEGMENT</div>
            <div class="ss-result-title">{segment_name}</div>
            <p style="color:#62545A; margin-top:12px;">
                {segment_descriptions[predicted_cluster]}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.metric("Predicted Cluster", predicted_cluster)

        st.success("Customer analysis completed successfully.")


# ==========================================
# PRODUCT RECOMMENDATIONS
# ==========================================

elif page == "Product Recommendations":

    st.markdown('<div class="ss-eyebrow">PRODUCT INTELLIGENCE · 02</div>',
                unsafe_allow_html=True)

    st.title("Product Recommendations")

    st.write(
        "Select a product from the catalogue to discover five similar "
        "products based on customer purchasing patterns."
    )

    st.divider()

    st.markdown('<div class="ss-section">Explore the catalogue</div>',
                unsafe_allow_html=True)

    selected_product = st.selectbox(
        "Search and select a product",
        options=product_codes,
        format_func=lambda code: (
            f"{code}  ·  {product_lookup.get(code, 'Unknown Product')}"
        )
    )

    st.markdown("")

    if st.button("Discover similar products", type="primary"):

        product_index = product_codes.index(selected_product)

        distances, indices = product_knn.kneighbors(
            product_sparse[product_index],
            n_neighbors=6
        )

        recommendations = []

        for distance, index in zip(
            distances.flatten(),
            indices.flatten()
        ):

            recommended_code = product_codes[index]

            if recommended_code == selected_product:
                continue

            recommendations.append({
                "StockCode": recommended_code,
                "Product Name": product_lookup.get(
                    recommended_code, "Unknown Product"
                ),
                "Similarity Score": round(float(1 - distance), 4)
            })

            if len(recommendations) == 5:
                break

        result_df = pd.DataFrame(recommendations)

        st.markdown('<div class="ss-section">Your recommendations</div>',
                    unsafe_allow_html=True)

        st.markdown(f"""
        <div class="ss-card">
            <div class="ss-eyebrow">SELECTED PRODUCT</div>
            <h3>{product_lookup.get(selected_product, 'Unknown Product')}</h3>
            <p style="color:#89847C;">Stock Code: {selected_product}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        for i, row in result_df.iterrows():

            score = float(row["Similarity Score"])

            st.markdown(f"""
            <div class="ss-card" style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between;
                            align-items:center;">
                    <div>
                        <div class="ss-eyebrow">RECOMMENDATION 0{i+1}</div>
                        <div style="font-weight:600; font-size:1rem;">
                            {row['Product Name']}
                        </div>
                        <div style="color:#89847C; font-size:0.8rem;">
                            Stock Code: {row['StockCode']}
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-family:'Playfair Display',serif;
                                    color:#824B56; font-size:1.5rem;">
                            {score:.2f}
                        </div>
                        <div style="font-size:0.7rem; color:#89847C;">
                            SIMILARITY
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "Similarity scores are cosine-similarity based values, "
            "not prediction accuracy percentages."
        )



# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="ss-footer" style="text-align:center; line-height:1.9;">
    SHOPPER SPECTRUM
    &nbsp; · &nbsp;
    CUSTOMER ANALYTICS & PRODUCT INTELLIGENCE
    <br>
    <span style="font-size:0.78rem;">
        © 2026 Harshita Mishra. All Rights Reserved.
    </span>
</div>
""", unsafe_allow_html=True)

