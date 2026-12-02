import hashlib
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
LABELS = [
    "cardboard", "glass", "metal",
    "paper", "plastic", "trash", "unsupported",
]

st.set_page_config(
    page_title="Smart Waste Sorting AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM DARK THEME CSS (Matches the modern dark dashboard aesthetic)
# =============================================================================
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Overall Background */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1f2937;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #94a3b8;
    }

    /* Custom Brand Header in Sidebar */
    .brand-container {
        padding: 10px 0 24px 0;
        border-bottom: 1px solid #1f2937;
        margin-bottom: 20px;
    }
    .brand-title {
        color: #10b981;
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: 1px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .brand-subtitle {
        color: #64748b;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 4px;
        font-weight: 600;
    }

    /* Headers */
    h1, h2, h3 {
        color: #f8fafc !important;
        font-weight: 700 !important;
    }
    
    .page-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 4px;
    }

    .page-subtitle {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-bottom: 24px;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.25rem !important;
        transition: all 0.2s ease-in-out !important;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25) !important;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 18px rgba(2, 132, 199, 0.4) !important;
    }

    /* Primary Submit Button */
    button[kind="primary"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.3) !important;
    }
    button[kind="primary"]:hover {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
    }

    /* Metric Boxes */
    [data-testid="stMetric"] {
        background: #162032;
        border: 1px solid #243049;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.25);
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    [data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 800 !important;
    }

    /* Status Badges */
    .badge-auto {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid #059669;
        padding: 12px 18px;
        border-radius: 8px;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 16px 0;
        font-size: 0.95rem;
    }

    .badge-review {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid #d97706;
        padding: 12px 18px;
        border-radius: 8px;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 16px 0;
        font-size: 0.95rem;
    }

    /* Radio & Inputs */
    [data-testid="stWidgetLabel"] {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
    }

    /* File Uploader Box */
    [data-testid="stFileUploader"] {
        background: #141c2e;
        border: 1px dashed #334155;
        border-radius: 10px;
        padding: 16px;
    }

    /* Dataframe Table styling */
    [data-testid="stDataFrame"] {
        background: #141c2e;
        border: 1px solid #1f2937;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


def api_request(method, endpoint, **kwargs):
    try:
        response = requests.request(
            method,
            f"{API_URL}{endpoint}",
            timeout=60,
            **kwargs,
        )
        response.raise_for_status()
        return response
    except requests.HTTPError:
        st.error(f"API Error: {response.text}")
    except requests.RequestException:
        st.error("Cannot reach the API. Ensure FastAPI is running on port 8000.")
    return None


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("""
    <div class="brand-container">
        <div class="brand-title">♻️ SMART SORT AI</div>
        <div class="brand-subtitle">Waste Classification Engine</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Classify Waste", "Review Bin", "Prediction History"],
        format_func=lambda x: {
            "Classify Waste": "📸  Classify Waste",
            "Review Bin": "🔍  Review Bin Queue",
            "Prediction History": "📊  Prediction History",
        }[x],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border: none; border-top: 1px solid #1f2937; margin: 24px 0;'>", unsafe_allow_html=True)

    st.markdown("<p style='font-size: 0.75rem; text-transform: uppercase; color: #64748b; font-weight: 700;'>System Status</p>", unsafe_allow_html=True)
    if st.button("Check API Connection", use_container_width=True):
        resp = api_request("GET", "/health")
        if resp is not None:
            st.success("● API Online (FastAPI: 8000)")
        else:
            st.error("○ API Offline")


# =============================================================================
# PAGE 1: CLASSIFY WASTE
# =============================================================================
if page == "Classify Waste":
    st.markdown('<div class="page-title">Classify Waste Item</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Upload a photo or capture via camera. Real-time inference with 95% threshold safety gate.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("""
        <div style="background: #141c2e; border: 1px solid #1f2937; border-radius: 12px; padding: 20px; margin-bottom: 20px;">
            <p style="color: #38bdf8; font-weight: 600; margin: 0 0 8px 0; font-size: 0.9rem;">ℹ️ Supported Materials</p>
            <p style="color: #94a3b8; font-size: 0.82rem; margin: 0;">Cardboard, Glass, Metal, Paper, Plastic, and Trash. Objects with confidence &lt; 95% will be routed to the Review Bin.</p>
        </div>
        """, unsafe_allow_html=True)

        source = st.radio(
            "Select Input Source",
            ["Upload Image", "Camera Snapshot"],
            horizontal=True,
        )

        if source == "Upload Image":
            photo = st.file_uploader(
                "Upload item image",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
        else:
            photo = st.camera_input("Take a snapshot", label_visibility="collapsed")

        if photo is not None:
            contents = photo.getvalue()
            photo_key = hashlib.sha256(contents).hexdigest()

            st.image(contents, caption="Selected Waste Item", use_container_width=True)

            if st.button("Run Classification", type="primary", use_container_width=True):
                if len(contents) > 10 * 1024 * 1024:
                    st.error("Image too large. Please select an image under 10 MB.")
                else:
                    st.session_state.pop("prediction", None)
                    with st.spinner("Analyzing material features via MobileNetV3..."):
                        response = api_request(
                            "POST",
                            "/predict",
                            files={
                                "file": (
                                    photo.name,
                                    contents,
                                    photo.type or "application/octet-stream",
                                )
                            },
                        )

                    if response is not None:
                        st.session_state["prediction"] = {
                            "photo_key": photo_key,
                            "result": response.json(),
                        }

    with col2:
        saved = st.session_state.get("prediction")
        if photo is not None and saved and saved["photo_key"] == photo_key:
            result = saved["result"]

            st.markdown('<div class="page-title" style="font-size: 1.4rem;">Inference Result</div>', unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            m1.metric("Predicted Material", result["predicted_material"].upper())
            m2.metric("Model Confidence", f"{result['confidence']:.1%}")

            # Decision Badge
            if result["decision"] == "auto_sort":
                st.markdown("""
                <div class="badge-auto">
                    <span style="font-size: 1.25rem;">✅</span>
                    <div>
                        <strong>ACCEPTED FOR AUTOMATIC SORTING</strong><br>
                        <span style="font-size: 0.8rem; opacity: 0.9;">Confidence meets the 95% threshold requirement.</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="badge-review">
                    <span style="font-size: 1.25rem;">⚠️</span>
                    <div>
                        <strong>DIVERTED TO REVIEW BIN</strong><br>
                        <span style="font-size: 0.8rem; opacity: 0.9;">Confidence below 95%. Queued for human verification.</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                f"Prediction Record ID: #{result['prediction_id']} | "
                f"Policy Threshold: {result['review_threshold']:.0%}"
            )

            st.markdown("<p style='font-size: 0.9rem; font-weight: 700; color: #cbd5e1; margin-top: 20px;'>Probability Distribution</p>", unsafe_allow_html=True)
            scores = pd.DataFrame(
                result["class_scores"].items(),
                columns=["Material", "Score"],
            ).set_index("Material")

            st.bar_chart(scores, color="#0284c7")
        else:
            st.markdown("""
            <div style="background: #141c2e; border: 1px dashed #243049; border-radius: 12px; padding: 60px 20px; text-align: center; color: #64748b;">
                <p style="font-size: 2.5rem; margin: 0 0 10px 0;">♻️</p>
                <p style="font-weight: 600; margin: 0; color: #94a3b8;">No Image Analyzed</p>
                <p style="font-size: 0.85rem; margin: 4px 0 0 0;">Upload or capture an image on the left to see model predictions and certainty scores.</p>
            </div>
            """, unsafe_allow_html=True)


# =============================================================================
# PAGE 2: REVIEW BIN
# =============================================================================
elif page == "Review Bin":
    st.markdown('<div class="page-title">Review Bin Queue</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Inspect ambiguous items diverted by the selective classification safety gate.</div>', unsafe_allow_html=True)

    if st.button("🔄 Refresh Queue"):
        st.rerun()

    notice = st.session_state.pop("review_notice", None)
    if notice:
        st.success(notice)

    response = api_request("GET", "/reviews", params={"limit": 200})

    if response is not None:
        records = response.json()["reviews"]

        if not records:
            st.markdown("""
            <div style="background: #141c2e; border: 1px solid #1f2937; border-radius: 12px; padding: 40px; text-align: center;">
                <p style="font-size: 2rem; margin: 0;">🎉</p>
                <h3 style="color: #10b981 !important; margin: 10px 0 4px 0;">Queue is Clear</h3>
                <p style="color: #94a3b8; font-size: 0.9rem; margin: 0;">All items have been reviewed or auto-sorted successfully.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.caption(f"Pending verification: {len(records)} items")
            items = {row["id"]: row for row in records}

            col_select, col_display = st.columns([1, 2], gap="large")

            with col_select:
                prediction_id = st.selectbox(
                    "Select Pending Item",
                    options=list(items),
                    format_func=lambda item_id: f"ID #{item_id} — {items[item_id]['filename']}",
                )
                item = items[prediction_id]

                st.markdown(f"""
                <div style="background: #141c2e; border: 1px solid #1f2937; border-radius: 10px; padding: 16px; margin-top: 15px;">
                    <p style="color: #64748b; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; margin: 0;">Model Guess</p>
                    <p style="color: #f8fafc; font-size: 1.1rem; font-weight: 700; margin: 2px 0 10px 0;">{item['predicted_material'].upper()}</p>
                    <p style="color: #64748b; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; margin: 0;">Certainty</p>
                    <p style="color: #f59e0b; font-size: 1.1rem; font-weight: 700; margin: 2px 0 0 0;">{item['confidence']:.1%}</p>
                </div>
                """, unsafe_allow_html=True)

            with col_display:
                img_resp = api_request("GET", f"/predictions/{prediction_id}/image")
                if img_resp is not None:
                    st.image(img_resp.content, caption=f"Pending Item ID #{prediction_id}", use_container_width=True)

                    with st.form(f"review_form_{prediction_id}"):
                        confirmed_label = st.selectbox(
                            "Operator Confirmed Material",
                            ["Select true material..."] + LABELS,
                        )
                        verified = st.checkbox("I have visually inspected this item.")
                        submit_btn = st.form_submit_button("Confirm & Save Review", type="primary")

                    if submit_btn:
                        if confirmed_label == "Select true material..." or not verified:
                            st.warning("Please confirm the image inspection and choose a valid material.")
                        else:
                            save_resp = api_request(
                                "POST",
                                f"/reviews/{prediction_id}",
                                json={"reviewed_label": confirmed_label},
                            )
                            if save_resp is not None:
                                st.session_state["review_notice"] = f"✅ Review saved: Item #{prediction_id} confirmed as {confirmed_label}."
                                st.rerun()


# =============================================================================
# PAGE 3: PREDICTION HISTORY
# =============================================================================
else:
    st.markdown('<div class="page-title">Prediction & Review History</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Live audit trail of all items processed through the SQLite database.</div>', unsafe_allow_html=True)

    if st.button("🔄 Refresh Records"):
        st.rerun()

    response = api_request("GET", "/predictions", params={"limit": 200})

    if response is not None:
        records = response.json()["predictions"]

        if records:
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No records recorded in the database yet.")