from pathlib import Path
import json

import numpy as np
import rasterio
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_ROOT = PROJECT_DIR / "dataset" / "processed" / "ImpactMesh-Flood"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "flood_maps"
MANIFEST_PATH = DATA_ROOT / "split_manifest.json"

SAMPLE_INDICES = [0, 10, 50, 100, 200]

CLASS_NAMES = ["No Water", "Permanent Water", "Flood Water"]
CLASS_COLORS = ["#202B3C", "#2586D1", "#E65353"]


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FloodScope | Flood Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #F3F6FA;
    }

    [data-testid="stHeader"] {
        background-color: transparent;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101D32 0%, #172B45 100%);
    }

    [data-testid="stSidebar"] * {
        color: #F1F5F9;
    }

    /* Sidebar dropdown styling (closed state) */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-radius: 8px;
        border-color: #CBD5E1 !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"],
    [data-testid="stSidebar"] [data-baseweb="select"] div,
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] svg,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] * {
        color: #172B45 !important;
        fill: #172B45 !important;
        -webkit-text-fill-color: #172B45 !important;
        opacity: 1 !important;
    }

    /* Dropdown menu list (portaled outside the sidebar) */
    div[data-baseweb="popover"] ul[role="listbox"],
    div[data-baseweb="popover"] li {
        background-color: #FFFFFF !important;
        color: #172B45 !important;
        opacity: 1 !important;
    }

    div[data-baseweb="popover"] li:hover,
    div[data-baseweb="popover"] li[aria-selected="true"] {
        background-color: #E6F4F5 !important;
        color: #172B45 !important;
    }

    .brand {
        font-size: 29px;
        font-weight: 800;
        letter-spacing: -1px;
        color: #FFFFFF;
    }

    .brand span {
        color: #36D6C3;
    }

    .sidebar-caption {
        color: #AABBD0;
        font-size: 12px;
        margin-bottom: 28px;
    }

    .hero {
        background: linear-gradient(115deg, #10243D, #1C4962);
        padding: 30px 34px;
        border-radius: 18px;
        margin-bottom: 24px;
        color: white;
        box-shadow: 0 8px 24px rgba(17, 43, 69, 0.12);
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        font-weight: 800;
        margin: 0;
        letter-spacing: -1px;
    }

    .hero p {
        color: #D1E4ED;
        margin-top: 9px;
        margin-bottom: 0;
        font-size: 14px;
    }

    .status-pill {
        display: inline-block;
        background: rgba(54, 214, 195, 0.15);
        border: 1px solid rgba(54, 214, 195, 0.5);
        color: #75F0DE;
        border-radius: 30px;
        padding: 6px 12px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 16px;
    }

    .section-heading {
        color: #172B45;
        font-size: 20px;
        font-weight: 750;
        margin: 12px 0 15px 0;
    }

    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E4EAF1;
        border-radius: 14px;
        padding: 16px 12px;
        box-shadow: 0 3px 12px rgba(20, 40, 65, 0.04);
        min-height: 125px;
        overflow: hidden;
    }

    .metric-label {
        color: #718096;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }

    .metric-value {
        color: #172B45;
        font-size: clamp(18px, 2vw, 25px);
        font-weight: 800;
        margin-top: 12px;
        white-space: nowrap;
    }

    .metric-note {
        color: #8493A5;
        font-size: 10px;
        margin-top: 6px;
    }

    .info-card {
        background: #FFFFFF;
        border: 1px solid #E4EAF1;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 12px;
    }

    .legend-item {
        display: inline-flex;
        align-items: center;
        margin-right: 20px;
        margin-bottom: 10px;
        color: #E2EDF7 !important;
        font-size: 13px;
        font-weight: 600;
    }

    .legend-dot {
        width: 10px;
        height: 10px;
        border-radius: 3px;
        display: inline-block;
        margin-right: 7px;
    }

    .small-note {
        color: #718096;
        font-size: 12px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E4EAF1;
        padding: 15px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #718096;
    }

    div[data-testid="stMetricValue"] {
        color: #172B45;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid #E2E8F0;
    }

    .stTabs [data-baseweb="tab"] {
        color: #526174;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        color: #087F8C;
    }

    .footer {
        text-align: center;
        color: #8290A1;
        font-size: 11px;
        padding: 25px 0 10px 0;
    }

    .stDownloadButton button {
        width: 100%;
        border-radius: 9px;
        background: #087F8C;
        color: white;
        border: none;
        font-weight: 600;
    }

    .stDownloadButton button:hover {
        background: #066875;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">FLOOD<span>SCOPE</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">SATELLITE FLOOD INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Map Controls")

    selected_index = st.selectbox(
        "Select satellite image",
        SAMPLE_INDICES,
        format_func=lambda x: f"Validation Sample {x}"
    )

    st.markdown("---")

    st.markdown("### Map Legend")

    for color, name in zip(CLASS_COLORS, CLASS_NAMES):
        st.markdown(
            f"""
            <div class="legend-item">
                <span class="legend-dot" style="background:{color}"></span>
                {name}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.caption("MODEL: U-NET + FOCAL/DICE")
    st.caption("DATASET: IBM–ESA IMPACTMESH")


# ==================================================
# 5. LOAD DATA
# ==================================================

if not MANIFEST_PATH.exists():
    st.error("Dataset manifest not found. Check your project folder.")
    st.stop()

with open(MANIFEST_PATH, "r") as file:
    manifest = json.load(file)

val_images = manifest["val"]["images"]

if isinstance(val_images, dict):
    image_paths = list(val_images.values())
else:
    image_paths = val_images


def resolve_image_path(path):

    path = Path(path)

    candidates = [
        path,
        PROJECT_DIR / path,
        DATA_ROOT / path
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Image not found: {path}")


prediction_path = OUTPUT_DIR / f"prediction_{selected_index}.tif"
flood_path = OUTPUT_DIR / f"flood_extent_{selected_index}.tif"

if not prediction_path.exists() or not flood_path.exists():
    st.error("Exported prediction files are missing. Run Notebook 05 export first.")
    st.stop()

try:
    image_path = resolve_image_path(image_paths[selected_index])

    with rasterio.open(image_path) as src:
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)

    with rasterio.open(prediction_path) as src:
        prediction = src.read(1)
        transform = src.transform
        crs = src.crs
        pixel_area = abs(
            transform.a * transform.e - transform.b * transform.d
        )

    with rasterio.open(flood_path) as src:
        flood_extent = src.read(1)

except Exception as error:
    st.error(f"Unable to load the selected image: {error}")
    st.stop()


# ==================================================
# 6. FLOOD STATISTICS
# ==================================================

total_pixels = flood_extent.size
flood_pixels = int(np.count_nonzero(flood_extent == 1))

flood_percentage = (
    flood_pixels / total_pixels * 100
    if total_pixels else 0
)

flood_area_km2 = flood_pixels * pixel_area / 1_000_000


# ==================================================
# 7. HERO HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <div class="status-pill">● EXPERIMENTAL MODEL OUTPUT</div>
    <h1>Flood Monitoring Dashboard</h1>
    <p>
        Satellite imagery analysis and AI-based flood extent estimation.
        Explore predicted water classes and geospatial outputs.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 8. SELECTED IMAGE DETAILS
# ==================================================

st.markdown(
    '<div class="section-heading">Selected Area Overview</div>',
    unsafe_allow_html=True
)

st.caption(
    f"Source image: {image_path.name}  |  "
    f"Coordinate system: {crs}  |  "
    f"Spatial resolution: 10 m"
)


# ==================================================
# 9. METRIC CARDS
# ==================================================

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Flood Coverage</div>
            <div class="metric-value">{flood_percentage:.2f}%</div>
            <div class="metric-note">Percentage of image pixels classified as flood</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Flood Area</div>
            <div class="metric-value">{flood_area_km2:.2f} km²</div>
            <div class="metric-note">Estimated area classified as flood</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Flood Pixels</div>
            <div class="metric-value">{flood_pixels:,}</div>
            <div class="metric-note">Pixels classified as flood water</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 10. DASHBOARD TABS
# ==================================================

overview_tab, maps_tab, download_tab, about_tab = st.tabs(
    ["Overview", "Map Layers", "Downloads", "About"]
)


# --------------------------------------------------
# OVERVIEW TAB
# --------------------------------------------------

with overview_tab:

    st.markdown(
        '<div class="section-heading">Satellite Image Preview</div>',
        unsafe_allow_html=True
    )

    st.image(
        rgb,
        caption="Original Sentinel-2 RGB Satellite Image",
        use_container_width=True
    )

    st.markdown(
        '<div class="section-heading">Predicted Class Distribution</div>',
        unsafe_allow_html=True
    )

    class_counts = np.bincount(
        prediction.flatten(),
        minlength=3
    )

    chart_col, details_col = st.columns([1.3, 1])

    with chart_col:

        fig, ax = plt.subplots(figsize=(7, 3.5))

        bars = ax.bar(
            CLASS_NAMES,
            class_counts,
            color=CLASS_COLORS,
            width=0.55
        )

        ax.set_ylabel("Number of Pixels")
        ax.set_title("Pixel Distribution by Predicted Class")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)

        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(bar.get_height()):,}",
                ha="center",
                va="bottom",
                fontsize=9
            )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with details_col:

        st.markdown('<div class="info-card">', unsafe_allow_html=True)

        for i, name in enumerate(CLASS_NAMES):
            percentage = class_counts[i] / prediction.size * 100

            st.write(f"**{name}**")
            st.progress(float(percentage / 100))
            st.caption(f"{class_counts[i]:,} pixels · {percentage:.2f}%")

        st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------
# MAP LAYERS TAB
# --------------------------------------------------

with maps_tab:

    st.markdown(
        '<div class="section-heading">Geospatial Prediction Layers</div>',
        unsafe_allow_html=True
    )

    map1, map2 = st.columns(2)

    with map1:

        st.markdown("**Three-Class Prediction**")

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.imshow(
            prediction,
            cmap=ListedColormap(CLASS_COLORS),
            vmin=0,
            vmax=2,
            interpolation="nearest"
        )

        ax.set_axis_off()

        legend_elements = [
            Patch(facecolor=CLASS_COLORS[i], label=CLASS_NAMES[i])
            for i in range(3)
        ]

        ax.legend(
            handles=legend_elements,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=3,
            frameon=False,
            fontsize=8
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with map2:

        st.markdown("**Binary Flood Extent**")

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.imshow(
            flood_extent,
            cmap=ListedColormap(["#E9EEF4", "#E65353"]),
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        ax.set_axis_off()

        legend_elements = [
            Patch(facecolor="#E9EEF4", label="Other"),
            Patch(facecolor="#E65353", label="Predicted Flood")
        ]

        ax.legend(
            handles=legend_elements,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=2,
            frameon=False,
            fontsize=8
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "The binary layer marks pixels predicted as Flood Water (class 2). "
        "It does not represent independently verified inundation."
    )


# --------------------------------------------------
# DOWNLOADS TAB
# --------------------------------------------------

with download_tab:

    st.markdown(
        '<div class="section-heading">Export Geospatial Results</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Download the selected image's GeoTIFF prediction layers "
        "for use in GIS software such as QGIS."
    )

    download1, download2 = st.columns(2)

    with download1:

        st.markdown("**Class Prediction Map**")
        st.caption("Contains No Water, Permanent Water and Flood Water classes.")

        with open(prediction_path, "rb") as file:
            prediction_bytes = file.read()

        st.download_button(
            "Download Class Map",
            data=prediction_bytes,
            file_name=f"prediction_{selected_index}.tif",
            mime="image/tiff",
            use_container_width=True
        )

    with download2:

        st.markdown("**Binary Flood Extent Map**")
        st.caption("1 = Predicted Flood Water, 0 = Other classes.")

        with open(flood_path, "rb") as file:
            flood_bytes = file.read()

        st.download_button(
            "Download Flood Extent",
            data=flood_bytes,
            file_name=f"flood_extent_{selected_index}.tif",
            mime="image/tiff",
            use_container_width=True
        )

    st.markdown("---")

    st.markdown("**Geospatial metadata**")

    st.write(f"CRS: `{crs}`")
    st.write(f"Raster dimensions: `{prediction.shape[1]} × {prediction.shape[0]}`")
    st.write(f"Pixel area: `{pixel_area:.0f} m²`")


# --------------------------------------------------
# ABOUT TAB
# --------------------------------------------------

with about_tab:

    st.markdown(
        '<div class="section-heading">About FloodScope</div>',
        unsafe_allow_html=True
    )

    st.write("""
    FloodScope is a satellite-based flood intelligence prototype
    developed to explore the use of deep learning for identifying
    water-related regions in satellite imagery.
    """)

    st.markdown("**Project methodology**")

    st.markdown("""
    1. Satellite imagery and corresponding masks are loaded.
    2. A U-Net segmentation model predicts three land/water classes.
    3. Predicted flood-water pixels are extracted.
    4. Georeferenced GeoTIFF maps are generated.
    5. Results are displayed through this Streamlit dashboard.
    """)

    st.markdown("**Technology stack**")

    st.write(
        "Python · PyTorch · U-Net · Rasterio · NumPy · "
        "Matplotlib · Streamlit"
    )

    st.warning("""
    **Model limitations:** The current model has weak flood-class
    performance and can produce false positives and false negatives.
    Predictions are experimental and should not be used for operational
    flood monitoring, emergency response or public safety decisions.
    """)


# ==================================================
# 11. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    FLOODSCOPE · SATELLITE-BASED FLOOD INTELLIGENCE<br>
    Experimental academic project | Deep Learning · Geospatial AI
</div>
""", unsafe_allow_html=True)

