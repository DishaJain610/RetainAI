
import os
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ai_recommendations import generate_retention_strategy


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RetainAI | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM DARK THEME
# =========================================================

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #E8EEF9;
}

[data-testid="stHeader"] {
    background: #0B1120;
}

[data-testid="stSidebar"] {
    background: #111B2E;
    border-right: 1px solid #26334A;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #B9C6DC;
}

h1, h2, h3 {
    color: #F1F5FC !important;
    font-weight: 700 !important;
}

p {
    color: #A9B7CC;
}

.hero {
    background: linear-gradient(115deg, #142B4D, #173E68, #155B72);
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 28px;
    border: 1px solid #315779;
}

.hero-title {
    font-size: 32px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 9px;
}

.hero-subtitle {
    color: #C5D9EB;
    font-size: 14px;
}

.eyebrow {
    color: #62D9D0;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.metric-card {
    background: linear-gradient(145deg, #17243A, #111C2E);
    border: 1px solid #293B56;
    border-radius: 16px;
    padding: 21px;
    min-height: 125px;
}

.metric-label {
    color: #9AABC3;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    color: #F4F7FC;
    font-size: 28px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    color: #56D6C8;
    font-size: 11px;
    margin-top: 7px;
}

.info-card {
    background: #152238;
    border: 1px solid #2A3C57;
    border-radius: 15px;
    padding: 22px;
    min-height: 145px;
}

.risk-high {
    background: #351E2B;
    border: 1px solid #A94E6B;
    border-radius: 15px;
    padding: 22px;
}

.risk-medium {
    background: #3A3020;
    border: 1px solid #A98946;
    border-radius: 15px;
    padding: 22px;
}

.risk-low {
    background: #15352F;
    border: 1px solid #318C79;
    border-radius: 15px;
    padding: 22px;
}

[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
    background: #111C2E !important;
    border: 1px solid #293B56 !important;
    border-radius: 12px !important;
    color: #E8EEF9 !important;
}

[data-testid="stExpander"] summary p {
    color: #DCE7F5 !important;
}

[data-baseweb="select"] > div {
    background-color: #17243A !important;
    border-color: #344965 !important;
    color: #E8EEF9 !important;
}

[data-baseweb="select"] span {
    color: #E8EEF9 !important;
}

[data-baseweb="select"] svg {
    fill: #A9B7CC !important;
}

[data-baseweb="tag"] {
    background-color: #176B68 !important;
    border: 1px solid #36CFC4 !important;
    color: #FFFFFF !important;
}

[data-baseweb="tag"] span {
    color: #FFFFFF !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
    background: #17243A !important;
}

[role="option"] {
    background: #17243A !important;
    color: #E8EEF9 !important;
}

[role="option"]:hover {
    background: #24415C !important;
}

input, textarea {
    background: #17243A !important;
    color: #E8EEF9 !important;
}

div[data-testid="stForm"] {
    background: #142138;
    border: 1px solid #293B56;
    border-radius: 16px;
    padding: 20px;
}

[data-testid="stMetric"] {
    background: #17243A;
    border: 1px solid #293B56;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #293B56;
    border-radius: 12px;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(100deg, #2779F5, #19B9B0);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    border: 1px solid #69DCD5;
    color: #FFFFFF;
}

hr {
    border-color: #293B56;
}

footer {
    visibility: hidden;
}
</style>
""")


# =========================================================
# 3. MODEL FEATURES
# =========================================================

# These are the exact 19 input columns used by the ML model.

MODEL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]


# =========================================================
# 4. LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():
    data = pd.read_csv("data/Telco-Customer-Churn.csv")

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    return data


@st.cache_resource
def load_model():
    model_path = "saved_model/churn_model.pkl"

    if not os.path.exists(model_path):
        return None

    return joblib.load(model_path)


try:
    df = load_data()
    model = load_model()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# =========================================================
# 5. REUSABLE UI FUNCTIONS
# =========================================================

def hero(title, subtitle, tag="CUSTOMER INTELLIGENCE"):
    st.html(f"""
    <div class="hero">
        <div class="eyebrow">{tag}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    """)


def metric_card(label, value, note):
    st.html(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """)


def plotly_theme(fig):
    fig.update_layout(
        paper_bgcolor="#152238",
        plot_bgcolor="#152238",
        font=dict(
            family="DM Sans",
            color="#DCE7F5",
            size=12
        ),
        title=dict(
            font=dict(color="#FFFFFF", size=18),
            x=0.03,
            xanchor="left"
        ),
        margin=dict(l=25, r=25, t=75, b=25),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#C3D0E2")
        ),
        hoverlabel=dict(
            bgcolor="#20334D",
            font_color="#FFFFFF"
        )
    )

    fig.update_xaxes(
        gridcolor="#293B56",
        zerolinecolor="#293B56",
        color="#A9B7CC"
    )

    fig.update_yaxes(
        gridcolor="#293B56",
        zerolinecolor="#293B56",
        color="#A9B7CC"
    )

    return fig


def show_table(data, **kwargs):
    st.dataframe(data, width="stretch", **kwargs)


def display_ai_strategy(customer, button_key):

    if st.button(
        "✦ Generate AI Retention Strategy",
        key=button_key,
        width="stretch"
    ):

        with st.spinner(
            "Gemini is analysing the customer profile..."
        ):

            try:
                strategy = generate_retention_strategy(customer)

                st.success(
                    "AI retention strategy generated successfully!"
                )

                st.markdown("### ✦ Personalised AI Retention Report")
                st.markdown(strategy)

            except Exception as error:
                st.error(f"AI recommendation failed: {error}")


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.html("""
    <div style="padding:12px 0 22px 0;">
        <div style="font-size:28px;font-weight:800;color:#FFFFFF;">
            ✦ Retain<span style="color:#42D5C9;">AI</span>
        </div>
        <div style="font-size:10px;color:#8195B3;letter-spacing:2px;">
            CUSTOMER INTELLIGENCE
        </div>
    </div>
    """)

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Customer Explorer",
            "Customer Segmentation",
            "Churn Prediction",
            "Retention Insights",
            "About RetainAI"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.html("""
    <div style="background:#172A42;padding:16px;border-radius:12px;">
        <div style="color:#56D6C8;font-weight:700;">
            ● SYSTEM ONLINE
        </div>
        <div style="font-size:12px;color:#A9B7CC;margin-top:7px;">
            ML prediction engine ready
        </div>
        <div style="font-size:12px;color:#A9B7CC;margin-top:5px;">
            Gemini AI integration enabled
        </div>
    </div>
    """)

    st.caption("RETAINAI • VERSION 1.0")


# =========================================================
# 7. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    hero(
        "Know your customers. Keep them longer.",
        "Monitor customer behaviour, explore churn patterns and discover retention opportunities."
    )

    st.markdown("### Business Overview")

    with st.expander(
        "⚙️ Customize Dashboard Filters",
        expanded=False
    ):

        c1, c2, c3 = st.columns(3)

        with c1:
            contracts = st.multiselect(
                "Contract Type",
                sorted(df["Contract"].dropna().unique()),
                default=sorted(df["Contract"].dropna().unique())
            )

        with c2:
            internet = st.multiselect(
                "Internet Service",
                sorted(df["InternetService"].dropna().unique()),
                default=sorted(df["InternetService"].dropna().unique())
            )

        with c3:
            statuses = st.multiselect(
                "Churn Status",
                ["Yes", "No"],
                default=["Yes", "No"]
            )

    filtered = df[
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internet)
        & df["Churn"].isin(statuses)
    ].copy()

    total = len(filtered)

    churned = int(
        (filtered["Churn"] == "Yes").sum()
    )

    retained = int(
        (filtered["Churn"] == "No").sum()
    )

    churn_rate = (
        churned / total * 100 if total else 0
    )

    # -----------------------------------------------------
    # NEW: MONTHLY REVENUE AT RISK
    # -----------------------------------------------------

    revenue_at_risk = 0

    if total > 0 and model is not None:

        try:

            overview_features = filtered[MODEL_FEATURES].copy()

            overview_features["TotalCharges"] = pd.to_numeric(
                overview_features["TotalCharges"],
                errors="coerce"
            )

            churn_probabilities = model.predict_proba(
                overview_features
            )[:, 1]

            revenue_at_risk = (
                filtered["MonthlyCharges"].to_numpy()
                * churn_probabilities
            ).sum()

        except Exception as error:

            st.warning(
                f"Revenue analysis unavailable: {error}"
            )

    # -----------------------------------------------------
    # FIVE KPI CARDS
    # -----------------------------------------------------

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        metric_card(
            "TOTAL CUSTOMERS",
            f"{total:,}",
            "Customers in selection"
        )

    with c2:
        metric_card(
            "CHURNED CUSTOMERS",
            f"{churned:,}",
            "Customers who left"
        )

    with c3:
        metric_card(
            "RETAINED CUSTOMERS",
            f"{retained:,}",
            "Customers who stayed"
        )

    with c4:
        metric_card(
            "CHURN RATE",
            f"{churn_rate:.2f}%",
            "Current selection"
        )

    with c5:
        metric_card(
            "MONTHLY REVENUE AT RISK",
            f"${revenue_at_risk:,.0f}",
            "Probability-weighted exposure"
        )

    if total == 0:

        st.warning(
            "No customers match your selected filters."
        )

    else:

        left, right = st.columns(2)

        with left:

            counts = (
                filtered["Churn"]
                .value_counts()
                .reindex(["No", "Yes"], fill_value=0)
            )

            counts = (
                counts.rename_axis("Status")
                .reset_index(name="Customers")
            )

            fig = px.pie(
                counts,
                names="Status",
                values="Customers",
                hole=0.65,
                title="Customer Churn Breakdown",
                color="Status",
                color_discrete_map={
                    "Yes": "#F16B86",
                    "No": "#35B9A8"
                }
            )

            fig.update_traces(
                textinfo="percent+label",
                marker=dict(
                    line=dict(color="#152238", width=3)
                )
            )

            st.plotly_chart(
                plotly_theme(fig),
                width="stretch"
            )

        with right:

            contract_data = pd.crosstab(
                filtered["Contract"],
                filtered["Churn"]
            ).reindex(
                columns=["No", "Yes"],
                fill_value=0
            ).reset_index()

            contract_data = contract_data.melt(
                id_vars="Contract",
                var_name="Status",
                value_name="Customers"
            )

            fig = px.bar(
                contract_data,
                x="Contract",
                y="Customers",
                color="Status",
                barmode="group",
                title="Customer Churn by Contract Type",
                color_discrete_map={
                    "Yes": "#F16B86",
                    "No": "#35B9A8"
                }
            )

            st.plotly_chart(
                plotly_theme(fig),
                width="stretch"
            )

        fig = px.scatter(
            filtered,
            x="tenure",
            y="MonthlyCharges",
            color="Churn",
            hover_data=[
                "customerID",
                "Contract",
                "InternetService"
            ],
            title="Customer Behaviour: Tenure vs Monthly Charges",
            color_discrete_map={
                "Yes": "#F16B86",
                "No": "#35B9A8"
            },
            labels={
                "tenure": "Tenure (Months)",
                "MonthlyCharges": "Monthly Charges ($)"
            }
        )

        st.plotly_chart(
            plotly_theme(fig),
            width="stretch"
        )

        with st.expander("View Filtered Customer Records"):
            show_table(filtered, hide_index=True)

    st.caption(
        "Revenue at risk is an estimate calculated by multiplying "
        "monthly charges by predicted churn probability. "
        "It is not confirmed lost revenue."
    )


# =========================================================
# 8. CUSTOMER EXPLORER PAGE
# =========================================================

elif page == "Customer Explorer":

    hero(
        "Customer Explorer",
        "Search, filter and understand individual customer profiles."
    )

    c1, c2 = st.columns([2, 1])

    with c1:
        search = st.text_input(
            "Search Customer ID",
            placeholder="Example: 7590-VHVEG"
        )

    with c2:
        contract_filter = st.selectbox(
            "Filter by Contract",
            ["All"] + sorted(df["Contract"].dropna().unique())
        )

    customer_data = df.copy()

    if search:
        customer_data = customer_data[
            customer_data["customerID"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    if contract_filter != "All":
        customer_data = customer_data[
            customer_data["Contract"] == contract_filter
        ]

    st.markdown(
        f"**{len(customer_data):,} customers found**"
    )

    show_table(customer_data, hide_index=True)

    if not customer_data.empty:

        st.markdown("### Customer Profile")

        selected_id = st.selectbox(
            "Select Customer",
            customer_data["customerID"].tolist()
        )

        customer = customer_data[
            customer_data["customerID"] == selected_id
        ].iloc[0]

        a, b, c, d = st.columns(4)

        a.metric(
            "Tenure",
            f"{customer['tenure']} months"
        )

        b.metric(
            "Monthly Charges",
            f"${customer['MonthlyCharges']:.2f}"
        )

        c.metric(
            "Contract",
            customer["Contract"]
        )

        d.metric(
            "Churn Status",
            customer["Churn"]
        )

        with st.expander("View Complete Customer Details"):
            st.json(customer.to_dict())


# =========================================================
# 9. CUSTOMER SEGMENTATION PAGE
# =========================================================

elif page == "Customer Segmentation":

    hero(
        "Customer Segmentation",
        "Discover customer groups and understand their behaviour.",
        "CUSTOMER ANALYTICS"
    )

    segment_file = "customer_segments.csv"

    if not os.path.exists(segment_file):

        st.warning(
            "Customer segmentation data not found."
        )

        st.code(
            "python customer_segmentation.py",
            language="powershell"
        )

        st.stop()

    segments = pd.read_csv(segment_file)

    required_columns = [
        "customerID",
        "Cluster",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Contract",
        "Churn"
    ]

    missing = [
        col for col in required_columns
        if col not in segments.columns
    ]

    if missing:
        st.error(
            "Missing columns: " + ", ".join(missing)
        )
        st.stop()

    segments["Cluster"] = pd.to_numeric(
        segments["Cluster"],
        errors="coerce"
    )

    segments = segments.dropna(
        subset=["Cluster"]
    )

    segments["Cluster"] = segments["Cluster"].astype(int)

    st.markdown("### Segment Overview")

    cluster_options = sorted(
        segments["Cluster"].unique().tolist()
    )

    selected_clusters = st.multiselect(
        "Choose Customer Clusters",
        cluster_options,
        default=cluster_options
    )

    filtered_segments = segments[
        segments["Cluster"].isin(selected_clusters)
    ]

    total = len(filtered_segments)

    avg_tenure = (
        filtered_segments["tenure"].mean()
        if total else 0
    )

    avg_charges = (
        filtered_segments["MonthlyCharges"].mean()
        if total else 0
    )

    churn_rate = (
        (filtered_segments["Churn"] == "Yes").mean() * 100
        if total else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "CUSTOMERS",
            f"{total:,}",
            "Selected segments"
        )

    with c2:
        metric_card(
            "AVG TENURE",
            f"{avg_tenure:.1f} months" if total else "N/A",
            "Average customer tenure"
        )

    with c3:
        metric_card(
            "AVG MONTHLY CHARGES",
            f"${avg_charges:.2f}" if total else "N/A",
            "Average monthly spending"
        )

    with c4:
        metric_card(
            "CHURN RATE",
            f"{churn_rate:.1f}%" if total else "N/A",
            "Selected segments"
        )

    if total == 0:

        st.info(
            "Select at least one customer cluster."
        )

    else:

        fig = px.scatter(
            filtered_segments,
            x="tenure",
            y="MonthlyCharges",
            color="Cluster",
            hover_data=[
                "customerID",
                "Contract",
                "Churn",
                "TotalCharges"
            ],
            title="Customer Groups by Tenure and Monthly Charges",
            labels={
                "tenure": "Tenure (Months)",
                "MonthlyCharges": "Monthly Charges ($)",
                "Cluster": "Customer Cluster"
            },
            color_discrete_sequence=px.colors.qualitative.Safe
        )

        st.plotly_chart(
            plotly_theme(fig),
            width="stretch"
        )

        profile = filtered_segments.groupby("Cluster").agg(
            Customers=("customerID", "count"),
            Average_Tenure=("tenure", "mean"),
            Average_Monthly_Charges=("MonthlyCharges", "mean"),
            Average_Total_Charges=("TotalCharges", "mean"),
            Churn_Rate=(
                "Churn",
                lambda x: (x == "Yes").mean() * 100
            )
        ).reset_index()

        st.markdown("### Customer Segment Profiles")

        show_table(
            profile.round(2),
            hide_index=True
        )

        fig = px.bar(
            profile,
            x="Cluster",
            y="Churn_Rate",
            color="Churn_Rate",
            title="Churn Rate Across Customer Clusters",
            color_continuous_scale="Teal",
            labels={
                "Churn_Rate": "Churn Rate (%)"
            }
        )

        st.plotly_chart(
            plotly_theme(fig),
            width="stretch"
        )

        st.markdown("### Explore Customers")

        columns_to_show = [
            "customerID",
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
            "Contract",
            "Churn",
            "Cluster"
        ]

        show_table(
            filtered_segments[columns_to_show],
            hide_index=True
        )

        csv_data = filtered_segments.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Segment Data",
            data=csv_data,
            file_name="retainai_customer_segments.csv",
            mime="text/csv",
            width="stretch"
        )


# =========================================================
# 10. CHURN PREDICTION PAGE
# =========================================================

elif page == "Churn Prediction":

    hero(
        "Predict Customer Churn",
        "Enter customer details and let the machine learning model estimate churn risk.",
        "AI PREDICTION ENGINE"
    )

    if model is None:
        st.error(
            "Saved model not found at saved_model/churn_model.pkl."
        )
        st.stop()

    with st.form("prediction_form"):

        st.markdown("### 01 — Personal Information")

        c1, c2, c3 = st.columns(3)

        with c1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen",
                [0, 1]
            )

        with c2:

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

        with c3:

            tenure = st.slider(
                "Tenure (Months)",
                0, 72, 12
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        st.divider()

        st.markdown("### 02 — Services")

        c1, c2, c3 = st.columns(3)

        with c1:

            phone = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        with c2:

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with c3:

            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()

        st.markdown("### 03 — Billing & Contract")

        c1, c2, c3 = st.columns(3)

        with c1:

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

        with c2:

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with c3:

            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0
        )

        submitted = st.form_submit_button(
            "✦ Analyse Customer Risk",
            width="stretch"
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet_service,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges
        }])

        try:

            prediction = model.predict(customer)[0]

            probability = model.predict_proba(customer)[0][1]

            customer_profile = customer.iloc[0].to_dict()

            customer_profile["Churn Probability"] = float(
                probability * 100
            )

            st.session_state[
                "prediction_customer_profile"
            ] = customer_profile

            st.divider()

            st.markdown("## Prediction Results")

            c1, c2 = st.columns(2)

            with c1:

                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={
                            "suffix": "%",
                            "font": {
                                "color": "#FFFFFF"
                            }
                        },
                        title={
                            "text": "CHURN PROBABILITY",
                            "font": {
                                "color": "#C4D2E5",
                                "size": 15
                            }
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100],
                                "tickcolor": "#A9B7CC"
                            },
                            "bar": {
                                "color": "#36CFC4"
                            },
                            "bgcolor": "#152238",
                            "bordercolor": "#293B56",
                            "steps": [
                                {
                                    "range": [0, 30],
                                    "color": "#174C42"
                                },
                                {
                                    "range": [30, 60],
                                    "color": "#665126"
                                },
                                {
                                    "range": [60, 100],
                                    "color": "#653044"
                                }
                            ]
                        }
                    )
                )

                fig.update_layout(
                    paper_bgcolor="#152238",
                    font_color="#FFFFFF",
                    height=300,
                    margin=dict(
                        l=25, r=25, t=65, b=20
                    )
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            with c2:

                if probability < 0.30:

                    st.html("""
                    <div class="risk-low">
                        <h2 style="color:#6CE2B9;">LOW RISK</h2>
                        <p>Customer is less likely to churn.</p>
                    </div>
                    """)

                elif probability < 0.60:

                    st.html("""
                    <div class="risk-medium">
                        <h2 style="color:#F5D27B;">MEDIUM RISK</h2>
                        <p>Customer may need additional attention.</p>
                    </div>
                    """)

                else:

                    st.html("""
                    <div class="risk-high">
                        <h2 style="color:#FF8BA5;">HIGH RISK</h2>
                        <p>Customer may be at risk of leaving.</p>
                    </div>
                    """)

                if prediction == 1:

                    st.error(
                        "Model prediction: Customer likely to churn."
                    )

                else:

                    st.success(
                        "Model prediction: Customer likely to stay."
                    )

                st.markdown("### Suggested Next Step")

                if probability >= 0.60:

                    st.write(
                        "Contact the customer, investigate service issues "
                        "and review suitable retention offers."
                    )

                elif probability >= 0.30:

                    st.write(
                        "Monitor engagement and consider a loyalty "
                        "or service satisfaction check-in."
                    )

                else:

                    st.write(
                        "Continue regular customer engagement "
                        "and monitor account activity."
                    )

            st.caption(
                "Predictions are model estimates, not guarantees. "
                "Risk bands are provisional and should be validated."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.info(
                "Check that the saved model is a preprocessing-and-model "
                "pipeline accepting the 19 original customer features."
            )

    if "prediction_customer_profile" in st.session_state:

        st.divider()

        st.markdown("## ✦ AI Retention Strategy")

        st.write(
            "Generate a personalised retention plan using Gemini AI "
            "based on the analysed customer's profile."
        )

        display_ai_strategy(
            st.session_state["prediction_customer_profile"],
            "prediction_ai_button"
        )


# =========================================================
# 11. RETENTION INSIGHTS PAGE
# =========================================================

elif page == "Retention Insights":

    hero(
        "Retention Intelligence",
        "Prioritise customers who may leave and explore practical retention actions.",
        "CUSTOMER RETENTION ANALYTICS"
    )

    if model is None:

        st.error(
            "Saved model not found at saved_model/churn_model.pkl."
        )

        st.stop()

    try:

        # Reuse the common feature list instead of repeating
        # all 19 columns again.

        customer_features = df[MODEL_FEATURES].copy()

        customer_features["TotalCharges"] = pd.to_numeric(
            customer_features["TotalCharges"],
            errors="coerce"
        )

        probabilities = model.predict_proba(
            customer_features
        )[:, 1]

        insights = df[[
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Churn"
        ]].copy()

        insights["Churn Probability"] = probabilities * 100

        insights["Risk Level"] = pd.cut(
            insights["Churn Probability"],
            bins=[-0.001, 30, 60, 100],
            labels=["Low", "Medium", "High"]
        )

        def retention_action(row):

            if row["Risk Level"] == "High":

                if row["Contract"] == "Month-to-month":

                    return (
                        "Discuss a suitable longer-term plan "
                        "or loyalty offer"
                    )

                if row["tenure"] < 12:

                    return (
                        "Offer onboarding support and check "
                        "early service experience"
                    )

                return (
                    "Contact the customer and investigate "
                    "service concerns"
                )

            if row["Risk Level"] == "Medium":

                if row["MonthlyCharges"] > 80:

                    return (
                        "Review plan value and suitable "
                        "service bundles"
                    )

                return (
                    "Schedule a customer satisfaction check-in"
                )

            return (
                "Maintain engagement and monitor satisfaction"
            )

        insights["Retention Recommendation"] = insights.apply(
            retention_action,
            axis=1
        )

        high_risk = int(
            (insights["Risk Level"] == "High").sum()
        )

        medium_risk = int(
            (insights["Risk Level"] == "Medium").sum()
        )

        low_risk = int(
            (insights["Risk Level"] == "Low").sum()
        )

        average_probability = insights[
            "Churn Probability"
        ].mean()

        st.markdown("### Risk Portfolio")

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            metric_card(
                "HIGH-RISK CUSTOMERS",
                f"{high_risk:,}",
                "Priority review group"
            )

        with c2:

            metric_card(
                "MEDIUM-RISK CUSTOMERS",
                f"{medium_risk:,}",
                "Customers to monitor"
            )

        with c3:

            metric_card(
                "LOW-RISK CUSTOMERS",
                f"{low_risk:,}",
                "Lower predicted risk"
            )

        with c4:

            metric_card(
                "AVERAGE CHURN RISK",
                f"{average_probability:.1f}%",
                "Mean model probability"
            )

        st.markdown("### Predicted Risk Distribution")

        risk_counts = (
            insights["Risk Level"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High"],
                fill_value=0
            )
            .rename_axis("Risk Level")
            .reset_index(name="Customers")
        )

        risk_fig = px.bar(
            risk_counts,
            x="Risk Level",
            y="Customers",
            color="Risk Level",
            title="Customers by Predicted Risk Level",
            color_discrete_map={
                "Low": "#35B9A8",
                "Medium": "#E8B85B",
                "High": "#F16B86"
            }
        )

        st.plotly_chart(
            plotly_theme(risk_fig),
            width="stretch"
        )

        st.markdown("### Customers Requiring Attention")

        risk_filter = st.selectbox(
            "Choose Risk Group",
            ["High", "Medium", "Low", "All"]
        )

        if risk_filter == "All":

            selected_insights = insights.copy()

        else:

            selected_insights = insights[
                insights["Risk Level"] == risk_filter
            ].copy()

        selected_insights = selected_insights.sort_values(
            "Churn Probability",
            ascending=False
        )

        display_columns = [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Churn Probability",
            "Risk Level",
            "Retention Recommendation"
        ]

        st.dataframe(
            selected_insights[display_columns].head(100),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Showing up to 100 customers, sorted by predicted "
            "churn probability."
        )

        # -------------------------------------------------
        # GEMINI AI RETENTION STRATEGY
        # -------------------------------------------------

        st.divider()

        st.markdown(
            "## ✦ Generate Customer Retention Strategy"
        )

        st.write(
            "Choose an individual customer and let Gemini AI "
            "prepare a personalised retention report."
        )

        if not selected_insights.empty:

            selected_customer_id = st.selectbox(
                "Select a Customer for AI Analysis",
                selected_insights["customerID"].tolist(),
                key="retention_ai_customer"
            )

            if st.button(
                "✦ Generate Personalised Strategy",
                key="retention_ai_button",
                width="stretch"
            ):

                customer_record = df[
                    df["customerID"] == selected_customer_id
                ].iloc[0].to_dict()

                probability_value = selected_insights.loc[
                    selected_insights["customerID"]
                    == selected_customer_id,
                    "Churn Probability"
                ].iloc[0]

                customer_record["Churn Probability"] = float(
                    probability_value
                )

                with st.spinner(
                    "Gemini is preparing your retention strategy..."
                ):

                    try:

                        strategy = generate_retention_strategy(
                            customer_record
                        )

                        st.success(
                            "AI retention strategy generated successfully!"
                        )

                        st.markdown(
                            "### ✦ Personalised AI Retention Report"
                        )

                        st.markdown(strategy)

                    except Exception as error:

                        st.error(
                            f"AI recommendation failed: {error}"
                        )

        else:

            st.info(
                "No customers available in this risk group."
            )

        # -------------------------------------------------
        # DOWNLOAD RETENTION REPORT
        # -------------------------------------------------

        csv_data = selected_insights.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Retention Report",
            data=csv_data,
            file_name="retainai_retention_insights.csv",
            mime="text/csv",
            width="stretch"
        )

        st.info(
            "Risk bands (below 30%, 30–60%, above 60%) are provisional. "
            "Recommendations are rule-based, not AI-generated. "
            "Validate model calibration and thresholds before "
            "using these results operationally."
        )

    except Exception as error:

        st.error(
            f"Unable to generate retention insights: {error}"
        )

        st.info(
            "The saved model must be a preprocessing-and-model "
            "pipeline that accepts the 19 original customer features. "
            "If your saved file contains only a fitted classifier, "
            "add its preprocessing steps."
        )


# =========================================================
# 12. ABOUT RETAINAI PAGE
# =========================================================

elif page == "About RetainAI":

    hero(
        "About RetainAI",
        "A machine learning project focused on customer intelligence and retention."
    )

    st.markdown("### Technology Stack")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.html("""
        <div class="info-card">
            <h3>Python</h3>
            <p>Data processing and model development.</p>
        </div>
        """)

    with c2:

        st.html("""
        <div class="info-card">
            <h3>Machine Learning</h3>
            <p>Random Forest Classifier and Scikit-learn.</p>
        </div>
        """)

    with c3:

        st.html("""
        <div class="info-card">
            <h3>Streamlit & Plotly</h3>
            <p>Interactive analytics and visualizations.</p>
        </div>
        """)

    st.markdown("### Generative AI")

    st.write(
        "RetainAI uses Google's Gemini API to generate personalised "
        "customer retention strategies and suggested communication "
        "based on customer profiles and predicted churn risk."
    )

    st.markdown("### Project Objective")

    st.write(
        "RetainAI analyses customer information to identify potential "
        "churn risks and support data-driven retention decisions."
    )

    st.markdown("### Project Capabilities")

    st.write("""
    - Customer churn prediction
    - Customer segmentation using K-Means
    - Interactive customer analytics
    - Churn risk assessment
    - Rule-based retention recommendations
    - Gemini-powered personalised retention strategies
    - AI-generated customer communication messages
    - Downloadable retention reports
    - Monthly revenue-at-risk estimation
    """)

    st.info(
        "Current saved prediction model: Random Forest Classifier"
    )


# =========================================================
# 13. FOOTER
# =========================================================

st.html("""
<div style="
    text-align:center;
    color:#647994;
    font-size:11px;
    border-top:1px solid #293B56;
    padding-top:22px;
    margin-top:40px;
">
    RETAINAI • CUSTOMER INTELLIGENCE PLATFORM
    <br><br>
    Built with Python, Machine Learning, Gemini AI and Streamlit
</div>
""")
