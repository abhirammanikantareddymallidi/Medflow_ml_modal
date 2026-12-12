"""
app.py
======
Streamlit web application for AI Medical Waste Classification.
Supports both TensorFlow/Keras and PyTorch MobileNetV3-Large backends.

Launch:
    streamlit run app.py
"""

import io
import pathlib

import numpy as np
import streamlit as st
from PIL import Image

# ─── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="AI Medical Waste Segregation System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Paths ──────────────────────────────────────────────────────────────────
import json as _json
BASE_DIR = pathlib.Path(__file__).parent.resolve()
KERAS_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.keras"
TORCH_MODEL_PATH = BASE_DIR / "models" / "medical_waste_mobilenetv3.pt"
CLASSES_JSON = BASE_DIR / "models" / "classes.json"
CLASSES_FILE = BASE_DIR / "classes.txt"

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.60
TOP_K = 5

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* ─ Page background ─ */
  .stApp {
    background: linear-gradient(135deg, #0f1117 0%, #1a1d2e 50%, #0f1117 100%);
    color: #e8eaf6;
  }

  /* ─ Sidebar ─ */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12162b 0%, #1a1d2e 100%);
    border-right: 1px solid #2d3154;
  }

  /* ─ Header card ─ */
  .header-card {
    background: linear-gradient(135deg, #1e2340 0%, #252a4a 100%);
    border: 1px solid #3d4270;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
  }
  .header-card h1 {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #4fc3f7, #7c4dff, #4fc3f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem 0;
  }
  .header-card p {
    color: #8892b0;
    font-size: 1.05rem;
    margin: 0;
  }

  /* ─ Glass cards ─ */
  .glass-card {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
  }
  .glass-card h3 {
    color: #a5b4fc;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 0 0 0.8rem 0;
  }

  /* ─ Bin indicator ─ */
  .bin-box {
    border-radius: 14px;
    padding: 1.4rem 1rem;
    text-align: center;
    margin: 0.6rem 0;
    font-weight: 700;
    font-size: 1.5rem;
    letter-spacing: 0.08em;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    transition: transform 0.2s ease;
  }
  .bin-box:hover { transform: translateY(-2px); }

  /* ─ Confidence bar ─ */
  .conf-track {
    background: rgba(255,255,255,0.08);
    border-radius: 50px;
    height: 10px;
    overflow: hidden;
    margin-top: 6px;
  }
  .conf-fill {
    height: 100%;
    border-radius: 50px;
    transition: width 0.8s ease;
  }

  /* ─ Top-K item ─ */
  .topk-item {
    display: flex;
    align-items: center;
    padding: 0.55rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
  }
  .topk-label { flex: 1; font-size: 0.9rem; }
  .topk-pct {
    width: 62px;
    text-align: right;
    font-weight: 600;
    color: #4fc3f7;
    font-size: 0.9rem;
  }
  .topk-bar-bg {
    width: 80px;
    height: 6px;
    background: rgba(255,255,255,0.08);
    border-radius: 50px;
    overflow: hidden;
    margin-left: 10px;
  }
  .topk-bar-fill {
    height: 100%;
    border-radius: 50px;
    background: linear-gradient(90deg, #4fc3f7, #7c4dff);
  }

  /* ─ Warning / low-confidence ─ */
  .low-conf-box {
    background: rgba(255, 152, 0, 0.12);
    border: 1px solid rgba(255, 152, 0, 0.4);
    border-radius: 12px;
    padding: 1.2rem;
    color: #ffb74d;
    font-size: 0.95rem;
  }

  /* ─ Disclaimer ─ */
  .disclaimer {
    background: rgba(255,193,7,0.07);
    border-left: 4px solid #ffc107;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-size: 0.85rem;
    color: #cfd8dc;
    line-height: 1.6;
    margin-top: 1rem;
  }

  /* ─ Section label ─ */
  .section-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #7986cb;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 4px;
  }
  .section-value {
    font-size: 1.05rem;
    font-weight: 500;
    color: #e8eaf6;
  }
</style>
""",
    unsafe_allow_html=True,
)


# ─── Model & Class Loading ───────────────────────────────────────────────────


@st.cache_resource(show_spinner=False)
def load_model_cached():
    """Load model once and cache it across sessions."""
    # 1. PyTorch model (primary backend)
    if TORCH_MODEL_PATH.exists():
        try:
            import torch
            from torch import nn
            from torchvision import models

            # ── CRITICAL: actually load the checkpoint from disk ──────────────
            print(f"\n[MODEL LOADER] Loading PyTorch checkpoint from: {TORCH_MODEL_PATH}")
            checkpoint = torch.load(str(TORCH_MODEL_PATH), map_location="cpu")
            # ─────────────────────────────────────────────────────────────────

            state_dict = (checkpoint["model_state_dict"]
                          if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
                          else checkpoint)

            # Read saved class names from checkpoint
            saved_classes = None
            if isinstance(checkpoint, dict):
                saved_classes = checkpoint.get("class_names", None)

            hidden_dim = state_dict["classifier.0.weight"].shape[0] if "classifier.0.weight" in state_dict else 512
            if "classifier.3.weight" in state_dict:
                num_classes = state_dict["classifier.3.weight"].shape[0]
            else:
                num_classes = len(saved_classes) if saved_classes else 22

            print(f"[MODEL LOADER] num_classes={num_classes}, hidden_dim={hidden_dim}")
            print(f"[MODEL LOADER] class_names from checkpoint: {saved_classes}")

            model = models.mobilenet_v3_large(weights=None)
            in_features = model.classifier[0].in_features
            model.classifier = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.Hardswish(),
                nn.Dropout(p=0.3),
                nn.Linear(hidden_dim, num_classes),
            )
            model.load_state_dict(state_dict)
            model.eval()
            print(f"[MODEL LOADER] PyTorch model loaded successfully. Output size: {num_classes}")
            return ("torch", model, saved_classes), None
        except Exception as e:
            import traceback
            err_msg = f"PyTorch load failed: {type(e).__name__}: {e}\n{traceback.format_exc()}"
            print(f"[MODEL LOADER] ERROR: {err_msg}")
            # Fall through to Keras

    # 2. Keras fallback
    if KERAS_MODEL_PATH.exists():
        try:
            import tensorflow as tf
            print(f"[MODEL LOADER] Loading Keras model from: {KERAS_MODEL_PATH}")
            model = tf.keras.models.load_model(str(KERAS_MODEL_PATH))
            print(f"[MODEL LOADER] Keras model loaded. Output shape: {model.output_shape}")
            return ("keras", model, None), None
        except Exception as e:
            print(f"[MODEL LOADER] Keras load failed: {e}")

    print("[MODEL LOADER] WARNING: No model could be loaded — running in DEMO mode (uniform predictions).")
    return ("demo", None, None), None


@st.cache_data(show_spinner=False)
def load_classes_cached():
    """
    Load class names in exact training order.
    Priority: models/classes.json > checkpoint class_names > classes.txt
    """
    # 1. Primary: classes.json saved by new train_torch.py
    if CLASSES_JSON.exists():
        try:
            with open(CLASSES_JSON, "r", encoding="utf-8") as f:
                d = _json.load(f)
            return [d[str(i)] for i in range(len(d))], None
        except Exception:
            pass

    # 2. Fallback: classes.txt
    if CLASSES_FILE.exists():
        try:
            with open(CLASSES_FILE, "r", encoding="utf-8") as f:
                classes = [ln.strip() for ln in f if ln.strip()]
            if classes:
                return classes, None
        except Exception:
            pass

    from waste_mapping import get_all_classes
    return get_all_classes(), None


# ─── Inference ──────────────────────────────────────────────────────────────


def run_inference(model_tuple, pil_img: Image.Image, fallback_class_names: list) -> dict:
    from waste_mapping import get_waste_info, normalize_class_name, WASTE_INFO

    engine_type, model, saved_classes = model_tuple
    class_names = saved_classes if (saved_classes and len(saved_classes) > 0) else fallback_class_names

    # Convert to RGB only — single-pass transform handles exact resizing & normalization
    img = pil_img.convert("RGB")

    if engine_type == "keras" and model is not None:
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

        arr = np.array(img.resize(IMG_SIZE, Image.BILINEAR), dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        probs = model.predict(arr, verbose=0)[0]
    elif engine_type == "torch" and model is not None:
        import torch
        from torchvision import transforms

        # Single-pass preprocessing: Resize → ToTensor → Normalize (ImageNet mean & std)
        transform = transforms.Compose(
            [
                transforms.Resize(IMG_SIZE),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
    else:
        # Fallback: uniform distribution
        probs = np.ones(len(class_names)) / len(class_names)

    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    class_name = class_names[top_idx] if top_idx < len(class_names) else f"class_{top_idx}"
    info = get_waste_info(class_name)

    # ── CLASSIFICATION VALIDATION LAYER ─────────────────────────────────────
    if info is not None:
        category = info["category"]
        bin_col = info["bin"]
        label = info["label"]
        desc = info["description"]
    else:
        category = "Non-Biomedical / Unrecognized Waste"
        bin_col = "Non-Biomedical / Unrecognized Waste"
        label = class_name.replace("_", " ").title()
        desc = "This item was not recognized under the standard Biomedical Waste categories."

    k = min(TOP_K, len(class_names))
    top_indices = np.argsort(probs)[::-1][:k]
    top_k = []
    for idx in top_indices:
        cn = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        ci = get_waste_info(cn)
        lbl = ci["label"] if ci else cn.replace("_", " ").title()
        top_k.append({"label": lbl, "class_name": cn, "prob": float(probs[idx])})

    # ── REQUIRED PREDICTION DEBUG OUTPUT ────────────────────────────────────
    print("\n========================================")
    print("PREDICTION DEBUG")
    print("========================================")
    print(f"Image shape: ({img.width}, {img.height}, 3)")
    print(f"Image preprocessing: Resize({IMG_SIZE[0]}, {IMG_SIZE[1]}) -> ToTensor() -> Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])")
    print(f"Predicted index: {top_idx}")
    print(f"Predicted class: {class_name}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print()
    print("Top 5 predictions:")
    for rank, item in enumerate(top_k[:5], 1):
        print(f"{rank}. {item['label']} ({item['class_name']}): {item['prob']*100:.2f}%")
    print()
    print(f"Mapped category: {category}")
    print(f"Mapped bin: {bin_col}")
    print("========================================")

    # Detailed class verification table for diagnostics
    print(f"Number of classes: {len(class_names)}")
    for i, name in enumerate(class_names):
        print(f"  {i:>2} {name}")
    print(f"Predicted index: {top_idx}")
    print(f"Predicted class: {class_name}")
    print(f"Confidence: {confidence:.6f}")
    print("\nTop 10 predictions:")
    top10_idx = np.argsort(probs)[::-1][:10]
    for rank, i in enumerate(top10_idx, 1):
        cn_i = class_names[i] if i < len(class_names) else f"class_{i}"
        print(f"  {rank:>2}. {cn_i:<35}: {probs[i]*100:6.2f}%")
    print("========================================\n")
    # ─────────────────────────────────────────────────────────────────────────

    return {
        "class_name": class_name,
        "confidence": confidence,
        "info": info,
        "category": category,
        "bin": bin_col,
        "label": label,
        "description": desc,
        "top_k": top_k,
        "low_conf": confidence < CONFIDENCE_THRESHOLD,
    }


# ─── UI Render Helpers ───────────────────────────────────────────────────────

BIN_CSS = {
    "YELLOW": ("background: linear-gradient(135deg, #FFD600, #FBC02D); color:#111111; border:3px solid #FFF59D;", "🟡", "YELLOW BIN"),
    "RED": ("background: linear-gradient(135deg, #E53935, #C62828); color:#FFFFFF; border:3px solid #FF8A80;", "🔴", "RED BIN"),
    "WHITE": ("background: linear-gradient(135deg, #FFFFFF, #EEEEEE); color:#111111; border:3px solid #BDBDBD;", "⬜", "WHITE BIN"),
    "BLUE": ("background: linear-gradient(135deg, #1E88E5, #1565C0); color:#FFFFFF; border:3px solid #90CAF9;", "🔵", "BLUE BIN"),
}

CONF_BAR_COLOUR = {
    "high": "linear-gradient(90deg, #43e97b, #38f9d7)",
    "medium": "linear-gradient(90deg, #f9d423, #f83600)",
    "low": "linear-gradient(90deg, #f83600, #c31432)",
}


def conf_colour(conf: float) -> str:
    if conf >= 0.80:
        return CONF_BAR_COLOUR["high"]
    elif conf >= CONFIDENCE_THRESHOLD:
        return CONF_BAR_COLOUR["medium"]
    return CONF_BAR_COLOUR["low"]


def get_bin_indicator_html(bin_colour: str) -> str:
    clean_bin = str(bin_colour).upper().replace(" BIN", "").strip()
    if clean_bin in BIN_CSS:
        style, emoji, title = BIN_CSS[clean_bin]
        sub = "RECOMMENDED BIOMEDICAL DISPOSAL"
    elif "NOT BIOMEDICAL" in clean_bin or "MUNICIPAL" in clean_bin:
        style = "background: linear-gradient(135deg, #37474F, #263238); color: #eceff1; border: 3px solid #78909c;"
        emoji = "♻️"
        title = "NON-BIOMEDICAL WASTE"
        sub = "GENERAL MUNICIPAL / RECYCLING STREAM"
    else:
        style = "background: linear-gradient(135deg, #4e342e, #3e2723); color: #ffccbc; border: 3px dashed #ff7043;"
        emoji = "⚠️"
        title = "Non-Biomedical / Unrecognized Waste"
        sub = "SEGREGATE MANUALLY / VERIFY FACILITY SOPS"

    return f"""
    <div class="bin-box" style="{style}">
        {emoji}&nbsp;&nbsp;{title}&nbsp;&nbsp;{emoji}
        <div style="font-size:0.75rem; font-weight:600; margin-top:6px; opacity:0.92; letter-spacing:0.04em;">
            {sub}
        </div>
    </div>
    """


def get_confidence_bar_html(confidence: float) -> str:
    pct = confidence * 100
    colour = conf_colour(confidence)
    return f"""
    <div style="margin-top:4px;">
      <div style="display:flex; justify-content:space-between; font-size:0.85rem; color:#a5b4fc; margin-bottom:4px;">
        <span>Confidence Score</span><span style="font-weight:700; color:#e8eaf6; font-size:1.1rem;">{pct:.2f}%</span>
      </div>
      <div class="conf-track">
        <div class="conf-fill" style="width:{pct:.1f}%; background:{colour};"></div>
      </div>
    </div>
    """


def get_top_k_html(top_k: list) -> str:
    html = ""
    for item in top_k:
        pct = item["prob"] * 100
        bw = min(80, int(pct * 0.8))
        html += f"""
        <div class="topk-item">
          <span class="topk-label">{item["label"]}</span>
          <span class="topk-pct">{pct:.2f}%</span>
          <div class="topk-bar-bg">
            <div class="topk-bar-fill" style="width:{bw}px;"></div>
          </div>
        </div>"""
    return html


def render_result(result: dict):
    bin_name = result["bin"]
    category = result["category"]
    label = result["label"]
    desc = result["description"]
    confidence = result["confidence"]
    top_k = result["top_k"]

    bin_html = get_bin_indicator_html(bin_name)
    conf_html = get_confidence_bar_html(confidence)
    topk_html = get_top_k_html(top_k)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(
            f"""
            <div class="glass-card">
              <h3>🗑 RECOMMENDED BIN</h3>
              {bin_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="glass-card">
              <h3>🔬 DETECTED ITEM</h3>
              <div class="section-value" style="font-size:1.35rem; font-weight:700; color:#e8eaf6;">{label}</div>
              <div style="margin-top:0.9rem;">
                <div class="section-label">WASTE CATEGORY</div>
                <div class="section-value" style="font-size:1.1rem; color:#c5cae9;">{category}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="glass-card">
              <h3>📊 CONFIDENCE</h3>
              {conf_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="glass-card">
              <h3>🏆 TOP PREDICTIONS</h3>
              {topk_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="glass-card">
          <h3>💡 DISPOSAL GUIDANCE</h3>
          <p style="color:#cfd8dc; line-height:1.7; margin:0; font-size:0.95rem;">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─── Sidebar ────────────────────────────────────────────────────────────────


def render_sidebar():
    from waste_mapping import COMPLIANCE_NOTE

    with st.sidebar:
        st.markdown("## 🏥 About")
        st.markdown(
            "This tool uses **MobileNetV3-Large** transfer learning to classify "
            "biomedical waste images and recommend the correct colour-coded bin "
            "as per **BMW Rules 2016 (India)**."
        )
        st.markdown("---")
        st.markdown("### 🎨 BMW Bin Rules")
        st.markdown(
            """
        - 🟡 **YELLOW BIN**: Anatomical waste, soiled cotton/dressings, expired drugs.
        - 🔴 **RED BIN**: Contaminated plastic waste (gloves, IV tubes, catheters).
        - ⬜ **WHITE BIN**: Metallic sharps, needles, scalpels, blades.
        - 🔵 **BLUE BIN**: Glassware, vials, ampoules, broken glass.
        - ♻️ **NON-BIOMEDICAL**: Municipal waste, clean water bottles, general trash.
        """
        )
        st.markdown("---")
        st.markdown("### ⚙️ Pipeline")
        st.markdown(
            """
        ```
        Image Upload
            ↓
        Resize (224×224) & Normalize
            ↓
        MobileNetV3-Large
            ↓
        Waste Item Classification
            ↓
        BMW 2016 Category Mapping
            ↓
        YELLOW / RED / WHITE / BLUE
        or NON-BIOMEDICAL WASTE
        ```
        """
        )
        st.divider()
        st.caption(COMPLIANCE_NOTE)


# ─── Main App ────────────────────────────────────────────────────────────────


def main():
    render_sidebar()

    st.markdown(
        """
    <div class="header-card">
      <h1>🏥 AI Medical Waste Segregation System</h1>
      <p>Deep Learning–Based Biomedical Waste Classification · MobileNetV3-Large</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    model_tuple, model_err = load_model_cached()
    class_names, cls_err = load_classes_cached()

    # ── Model status banner ──────────────────────────────────────────────────
    engine_type, _model, saved_classes = model_tuple
    active_class_names = saved_classes if (saved_classes and len(saved_classes) > 0) else class_names
    if engine_type == "demo":
        st.error(
            "⚠️ **Model not loaded** — running in DEMO mode (uniform predictions). "
            "Check that `models/medical_waste_mobilenetv3.pt` exists and is a valid checkpoint."
        )
    else:
        st.success(
            f"✅ Model loaded · Engine: **{engine_type.upper()}** · "
            f"Classes: **{len(active_class_names)}** · "
            f"Checkpoint: `{TORCH_MODEL_PATH.name if engine_type == 'torch' else KERAS_MODEL_PATH.name}`"
        )
    # ────────────────────────────────────────────────────────────────────────

    st.markdown("### 📤 Upload Waste Image")
    uploaded = st.file_uploader(
        "Upload",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG, JPEG, or PNG image of a medical waste item.",
        label_visibility="collapsed",
    )

    # Session state for demo sample persistence
    if "selected_sample_path" not in st.session_state:
        st.session_state.selected_sample_path = None

    # Add quick sample selector for easy testing
    sample_dir = BASE_DIR / "sample_images"
    sample_files = sorted(list(sample_dir.glob("*.jpg"))) if sample_dir.exists() else []

    if sample_files:
        st.markdown(
            "<div style='font-size:0.85rem; color:#a5b4fc; margin-top:8px;'>Or select a quick demo sample:</div>",
            unsafe_allow_html=True,
        )
        sample_cols = st.columns(len(sample_files))
        for i, sf in enumerate(sample_files):
            btn_label = sf.stem.replace("_", " ").title()
            if sample_cols[i].button(f"🔍 {btn_label}", key=f"sample_btn_{i}", use_container_width=True):
                st.session_state.selected_sample_path = str(sf)

    active_image = None
    if uploaded is not None:
        try:
            active_image = Image.open(io.BytesIO(uploaded.getvalue()))
            st.session_state.selected_sample_path = None
        except Exception:
            st.error("The uploaded file is corrupted or not a valid image.")
            return
    elif st.session_state.selected_sample_path is not None and pathlib.Path(st.session_state.selected_sample_path).exists():
        active_image = Image.open(st.session_state.selected_sample_path)

    if active_image is not None:
        col_img, col_result = st.columns([1, 2], gap="large")

        with col_img:
            st.markdown(
                """
                <div class="glass-card">
                  <h3>🖼 Selected Image</h3>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image(active_image, use_container_width=True)
            st.caption(f"Dimensions: {active_image.width} × {active_image.height} px")

        with col_result:
            with st.spinner("🔬 Analysing waste item …"):
                try:
                    result = run_inference(model_tuple, active_image, class_names)
                except Exception as e:
                    st.error("An error occurred during inference.")
                    st.caption(f"Detail: {type(e).__name__}: {e}")
                    return

            render_result(result)

    else:
        st.markdown(
            """
        <div class="glass-card" style="text-align:center; padding:3rem;">
          <div style="font-size:3.5rem; margin-bottom:1rem;">🔬</div>
          <div style="font-size:1.1rem; color:#8892b0;">
            Upload a JPG, JPEG, or PNG image of a medical waste item<br>
            or click a demo sample above to receive an instant bin recommendation.
          </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
    <div class="disclaimer">
      <strong>⚠️ Safety Disclaimer</strong><br>
      This system is an AI-assisted educational classification tool. It should
      not replace official biomedical waste management guidelines, trained
      personnel, or institutional procedures. Always follow the applicable local
      biomedical waste regulations and healthcare facility protocols.
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
