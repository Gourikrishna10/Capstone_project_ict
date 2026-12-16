import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image
import numpy as np
import io
import base64
import hashlib
from model_code import ResidualDenseBlock, RRDB, Generator
from heatmap_module import enhancement_heatmap

WEIGHTS_PATH = "generator_epoch_200.pth"
SCALE = 4

# ----------------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Satellite Super-Resolution",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Styling: immersive dark "globe" interface with glass panels
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

    :root {
        --accent: #8ab4f8;
        --accent-2: #5b8def;
        --ink: #e8eaed;
        --muted: rgba(232,234,237,0.58);
        --glass: rgba(18,22,34,0.62);
        --line: rgba(255,255,255,0.08);
    }

    html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; color-scheme: dark; }
    .stApp { color: var(--ink); }

    /* Deep-space backdrop with a faint starfield */
    .stApp {
        background:
            radial-gradient(1200px 600px at 75% -10%, rgba(66,110,220,0.20), transparent 60%),
            radial-gradient(900px 500px at 5% 110%, rgba(40,160,140,0.10), transparent 60%),
            #05070d;
    }
    .stApp::before {
        content: ''; position: fixed; inset: 0; pointer-events: none; opacity: 0.35;
        background-image:
            radial-gradient(1px 1px at 20px 30px, #fff, transparent),
            radial-gradient(1px 1px at 120px 80px, rgba(255,255,255,0.7), transparent),
            radial-gradient(1.5px 1.5px at 200px 160px, rgba(255,255,255,0.8), transparent),
            radial-gradient(1px 1px at 60px 190px, rgba(255,255,255,0.5), transparent);
        background-size: 240px 240px;
    }

    /* Hide Streamlit chrome (keep the sidebar toggle) */
    #MainMenu, footer, .stAppDeployButton, [data-testid="stToolbar"] { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1280px; padding-top: 1.2rem; padding-bottom: 2.5rem; }

    /* Glass surface */
    .glass {
        background: var(--glass);
        backdrop-filter: blur(18px) saturate(140%);
        -webkit-backdrop-filter: blur(18px) saturate(140%);
        border: 1px solid var(--line);
        border-radius: 18px;
    }

    /* Top bar */
    .topbar { display: flex; align-items: center; justify-content: space-between;
              padding: 0.65rem 1rem; margin-bottom: 1.1rem; box-shadow: 0 10px 40px rgba(0,0,0,0.35); }
    .brand { display: flex; align-items: center; gap: 0.7rem; font-weight: 600; letter-spacing: -0.01em; font-size: 1.02rem; }
    .brand small { color: var(--muted); font-weight: 400; margin-left: 0.2rem; }
    .logo { width: 22px; height: 22px; border-radius: 50%;
            background: radial-gradient(circle at 32% 28%, #cfe0ff, #5b8def 45%, #0b1a45 100%);
            box-shadow: 0 0 14px rgba(138,180,248,0.55); }
    .pills { display: flex; gap: 0.5rem; }
    .pill { font-size: 0.76rem; padding: 0.28rem 0.7rem; border-radius: 999px; color: var(--ink);
            background: rgba(255,255,255,0.06); border: 1px solid var(--line); display: inline-flex; align-items: center; gap: 0.4rem; }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 8px #4ade80; }
    .dot.off { background: #f87171; box-shadow: 0 0 8px #f87171; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: rgba(10,13,22,0.80); backdrop-filter: blur(20px);
                                border-right: 1px solid var(--line); }
    .side-title { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
                  color: var(--muted); margin: 0.2rem 0 0.8rem 0; }

    /* Uploader */
    [data-testid="stFileUploaderDropzone"] { background: var(--glass); border: 1.5px dashed rgba(138,180,248,0.35);
        border-radius: 16px; padding: 1.1rem; transition: all .2s ease; }
    [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); background: rgba(138,180,248,0.07); }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 999px; font-weight: 500; padding: 0.55rem 1.2rem; transition: all .2s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, var(--accent), var(--accent-2)); color: #06101f; border: none;
        box-shadow: 0 6px 24px rgba(91,141,239,0.35);
    }
    .stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 10px 30px rgba(91,141,239,0.5); color: #06101f; }
    .stButton > button[kind="secondary"], .stDownloadButton > button {
        background: rgba(255,255,255,0.06); border: 1px solid var(--line); color: var(--ink);
    }
    .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover { border-color: var(--accent); color: var(--accent); }

    /* Stage container */
    [data-testid="stVerticalBlockBorderWrapper"] { background: rgba(18,22,34,0.55); border: 1px solid var(--line);
        border-radius: 22px; backdrop-filter: blur(14px); box-shadow: 0 20px 60px rgba(0,0,0,0.45); }
    [data-testid="stImage"] img { border-radius: 14px; }

    /* Status bar */
    .statbar { display: flex; flex-wrap: wrap; gap: 0.4rem 1.6rem; padding: 0.7rem 1.1rem; margin-top: 1rem; }
    .stat { display: flex; flex-direction: column; gap: 1px; }
    .stat span { font-size: 0.66rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--muted); }
    .stat b { font-weight: 500; font-size: 0.9rem; font-family: ui-monospace, 'SF Mono', Menlo, Consolas, monospace; }

    /* Heatmap legend */
    .legend { display: flex; align-items: center; gap: 0.7rem; font-size: 0.75rem; color: var(--muted); margin-top: 0.7rem; }
    .legend .bar { flex: 1; max-width: 260px; height: 8px; border-radius: 99px;
                   background: linear-gradient(90deg, #1e3cff, #00c8ff, #7dff6a, #ffd400, #ff3b1f); }

    /* Hero / empty state */
    .hero { text-align: center; padding: 1rem 1rem 0 1rem; }
    .orb-wrap { position: relative; width: 360px; height: 250px; margin: 1.6rem auto 0.4rem auto;
                display: flex; align-items: center; justify-content: center; }
    .orb { width: 200px; height: 200px; border-radius: 50%; position: relative; overflow: hidden;
           background: radial-gradient(circle at 32% 28%, #cfe0ff 0%, #5b8def 32%, #0e2a73 62%, #02040a 100%);
           box-shadow: 0 0 90px rgba(138,180,248,0.35), inset -30px -40px 80px rgba(0,0,0,0.6); }
    .orb::before { content: ''; position: absolute; inset: 0; border-radius: 50%;
        background:
            repeating-linear-gradient(90deg, rgba(255,255,255,0.12) 0 1px, transparent 1px 30px),
            repeating-linear-gradient(0deg, rgba(255,255,255,0.10) 0 1px, transparent 1px 30px);
        animation: drift 14s linear infinite; }
    @keyframes drift { from { background-position: 0 0, 0 0; } to { background-position: 60px 0, 0 0; } }
    .ring { position: absolute; left: 50%; top: 50%; border-radius: 50%; border: 1px solid rgba(138,180,248,0.30); }
    .ring::after { content: ''; position: absolute; top: -4px; left: 50%; width: 8px; height: 8px; margin-left: -4px;
                   border-radius: 50%; background: var(--accent); box-shadow: 0 0 14px var(--accent); }
    .r1 { width: 340px; height: 340px; margin: -170px 0 0 -170px; animation: spin1 22s linear infinite; }
    .r2 { width: 270px; height: 270px; margin: -135px 0 0 -135px; animation: spin2 30s linear infinite; opacity: .7; }
    @keyframes spin1 { from { transform: rotateX(74deg) rotateZ(0deg); } to { transform: rotateX(74deg) rotateZ(360deg); } }
    @keyframes spin2 { from { transform: rotateX(74deg) rotateY(22deg) rotateZ(360deg); } to { transform: rotateX(74deg) rotateY(22deg) rotateZ(0deg); } }
    .hero-title { font-size: 2.1rem; font-weight: 600; letter-spacing: -0.03em; margin-top: 0.4rem; }
    .hero-sub { color: var(--muted); margin-top: 0.4rem; font-size: 1rem; }
    .chips { display: flex; justify-content: center; gap: 0.6rem; margin: 1.2rem 0 1.6rem 0; }
    .chips span { font-size: 0.78rem; padding: 0.3rem 0.8rem; border-radius: 999px; background: rgba(255,255,255,0.05); border: 1px solid var(--line); color: var(--muted); }

    .app-footer { text-align: center; color: var(--muted); font-size: 0.75rem; margin-top: 2rem; letter-spacing: 0.02em; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    """Load the ESRGAN generator once and cache it. Returns (model, device, error)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Generator(in_channels=3, num_filters=64, num_blocks=16)
    try:
        checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
        model.load_state_dict(checkpoint)
    except Exception as e:
        return None, device, str(e)
    model.eval()
    model.to(device)
    return model, device, None


# ----------------------------------------------------------------------------
# Image processing
# ----------------------------------------------------------------------------
def preprocess_image(image, make_square=False, square_method="pad", max_size=None):
    """Convert PIL image to a normalized tensor (optionally resized / squared)."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    if max_size is not None:
        w, h = image.size
        if max(w, h) > max_size:
            if w > h:
                new_w, new_h = max_size, int(h * max_size / w)
            else:
                new_h, new_w = max_size, int(w * max_size / h)
            image = image.resize((new_w, new_h), Image.BICUBIC)

    if make_square:
        w, h = image.size
        if w != h:
            if square_method == "pad":
                max_dim = max(w, h)
                new_image = Image.new("RGB", (max_dim, max_dim), (0, 0, 0))
                new_image.paste(image, ((max_dim - w) // 2, (max_dim - h) // 2))
                image = new_image
            elif square_method == "crop":
                min_dim = min(w, h)
                left, top = (w - min_dim) // 2, (h - min_dim) // 2
                image = image.crop((left, top, left + min_dim, top + min_dim))
            elif square_method == "resize":
                max_dim = max(w, h)
                image = image.resize((max_dim, max_dim), Image.BICUBIC)

    img_array = np.array(image).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    return img_tensor, image


def postprocess_image(tensor):
    """Convert model output tensor back to a PIL image."""
    img_tensor = torch.clamp(tensor.squeeze(0), 0, 1)
    img_array = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(img_array)


def generate_super_resolution(model, device, input_image, make_square=False,
                              square_method="pad", max_size=None):
    """Run the generator and return (output_image, processed_input)."""
    img_tensor, processed_input = preprocess_image(input_image, make_square, square_method, max_size)
    img_tensor = img_tensor.to(device)
    with torch.no_grad():
        output_tensor = model(img_tensor)
    return postprocess_image(output_tensor), processed_input


def image_to_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Before / after comparison slider (custom HTML component)
# ----------------------------------------------------------------------------
def to_data_uri(img):
    """Embed an image in HTML. PNG for small images, high-quality JPEG for large ones."""
    img = img.convert("RGB")
    buf = io.BytesIO()
    if img.size[0] * img.size[1] <= 1_200_000:
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=95, subsampling=0)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


SLIDER_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:Inter,system-ui,sans-serif;overflow:hidden}
.wrap{position:relative;margin:0 auto;width:min(100vw,calc(100vh * __RATIO__));aspect-ratio:__RATIO__;
border-radius:16px;overflow:hidden;user-select:none;touch-action:none;cursor:ew-resize;
box-shadow:0 20px 60px rgba(0,0,0,.55);outline:1px solid rgba(255,255,255,.08)}
img{position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none}
#top{clip-path:inset(0 50% 0 0)}
.handle{position:absolute;top:0;bottom:0;left:50%;width:2px;margin-left:-1px;background:rgba(255,255,255,.92);box-shadow:0 0 14px rgba(0,0,0,.6)}
.knob{position:absolute;top:50%;left:50%;width:44px;height:44px;margin:-22px;border-radius:50%;
background:rgba(20,24,36,.72);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
border:1.5px solid rgba(255,255,255,.92);display:grid;place-items:center;color:#fff;font-size:13px;letter-spacing:2px}
.tag{position:absolute;top:14px;padding:6px 13px;border-radius:999px;background:rgba(15,18,28,.65);
backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);color:#e8eaed;font-size:12px;letter-spacing:.05em;
border:1px solid rgba(255,255,255,.14)}
.l{left:14px}.r{right:14px}
</style></head><body>
<div class="wrap" id="w">
<img src="__AFTER__"><img id="top" src="__BEFORE__">
<div class="tag l">Bicubic</div><div class="tag r">Enhanced</div>
<div class="handle" id="h"><div class="knob">&#9664;&#9654;</div></div>
</div>
<script>
const w=document.getElementById('w'),t=document.getElementById('top'),h=document.getElementById('h');
function setPos(p){p=Math.max(0,Math.min(100,p));t.style.clipPath='inset(0 '+(100-p)+'% 0 0)';h.style.left=p+'%';}
function move(e){const r=w.getBoundingClientRect();setPos((e.clientX-r.left)/r.width*100);}
w.addEventListener('pointerdown',e=>{w.setPointerCapture(e.pointerId);move(e);w.onpointermove=move;});
w.addEventListener('pointerup',()=>{w.onpointermove=null;});
setPos(50);
</script></body></html>"""


def build_compare_html(before, after):
    ratio = after.size[0] / after.size[1]
    html = (
        SLIDER_TEMPLATE
        .replace("__RATIO__", f"{ratio:.5f}")
        .replace("__BEFORE__", to_data_uri(before))
        .replace("__AFTER__", to_data_uri(after))
    )
    height = int(max(320, min(760, 1000 / ratio + 4)))
    return html, height


def status_bar(items):
    cells = "".join(f'<div class="stat"><span>{k}</span><b>{v}</b></div>' for k, v in items)
    st.markdown(f'<div class="statbar glass">{cells}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sidebar: settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">Processing</div>', unsafe_allow_html=True)

    auto_resize = st.toggle(
        "Limit input size",
        value=True,
        help="Downscale large images before processing. Recommended on CPU.",
    )
    if auto_resize:
        max_size = st.select_slider(
            "Max input size (px)",
            options=[64, 128, 192, 256, 320, 384, 448, 512],
            value=256,
        )
    else:
        max_size = None

    make_square = st.toggle(
        "Convert to square",
        value=False,
        help="The model was trained on square images, so this may improve results.",
    )
    if make_square:
        square_method = st.radio(
            "Method",
            options=["pad", "crop", "resize"],
            captions=["Add black borders", "Center crop", "Stretch"],
        )
    else:
        square_method = "pad"

    st.divider()
    with st.expander("About the model"):
        st.markdown(
            f"""
            **ESRGAN** generator  
            Upscale factor: **{SCALE}×**  
            Filters: 64 · RRDB blocks: 16  
            Weights: `{WEIGHTS_PATH}`
            """
        )

model, device, model_error = load_model()
device_label = device.type.upper() if device is not None else "N/A"

# ----------------------------------------------------------------------------
# Top bar
# ----------------------------------------------------------------------------
dot_class = "dot" if model is not None else "dot off"
model_state = "Model ready" if model is not None else "Model unavailable"
st.markdown(
    f'<div class="topbar glass">'
    f'<div class="brand"><span class="logo"></span>Satellite Super-Resolution<small>ESRGAN</small></div>'
    f'<div class="pills"><span class="pill"><span class="{dot_class}"></span>{model_state}</span>'
    f'<span class="pill">{device_label}</span><span class="pill">{SCALE}× upscale</span></div>'
    f'</div>',
    unsafe_allow_html=True,
)

if model is None:
    st.error(f"Model could not be loaded. Check that `{WEIGHTS_PATH}` exists.\n\n{model_error}")

# ----------------------------------------------------------------------------
# Upload
# ----------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Import a satellite image",
    type=["jpg", "jpeg", "png", "tif", "tiff"],
    label_visibility="collapsed",
)

if uploaded_file is None:
    st.markdown(
        f"""<div class="hero">
<div class="orb-wrap"><div class="ring r1"></div><div class="ring r2"></div><div class="orb"></div></div>
<div class="hero-title">See the Earth in finer detail</div>
<div class="hero-sub">Import a low-resolution satellite image and reconstruct it at {SCALE}× resolution.</div>
<div class="chips"><span>JPG · PNG · TIFF</span><span>ESRGAN</span><span>{SCALE}× upscale</span></div>
</div>""",
        unsafe_allow_html=True,
    )
else:
    original_image = Image.open(uploaded_file)

    _, processed_image = preprocess_image(
        original_image,
        make_square=make_square,
        square_method=square_method,
        max_size=max_size if auto_resize else None,
    )

    # Invalidate stale results when the input (or settings) change
    input_signature = hashlib.sha256(
        str(processed_image.size).encode() + processed_image.tobytes()
    ).hexdigest()
    if st.session_state.get("input_signature") != input_signature:
        for key in ("output_image", "heatmap_image", "heatmap_overlay", "heatmap_stats",
                    "processed_input", "input_signature", "cmp_html", "cmp_height", "png_bytes"):
            st.session_state.pop(key, None)

    has_result = "output_image" in st.session_state

    if max(processed_image.size) > 512 and not auto_resize:
        st.warning("Large image: processing may take several minutes on CPU.")

    # ---- Control row
    c_layer, c_run, c_dl = st.columns([5, 1.7, 2.0], vertical_alignment="center")

    layer = "Compare"
    with c_layer:
        if has_result:
            layer = st.segmented_control(
                "Layer",
                ["Compare", "Enhanced", "Heatmap", "Overlay"],
                default="Compare",
                key="layer",
                label_visibility="collapsed",
            ) or "Compare"
        else:
            st.caption(f"Preview · {uploaded_file.name}")

    with c_run:
        run = st.button(
            "Enhance image" if not has_result else "Re-run",
            type="primary" if not has_result else "secondary",
            width="stretch",
            disabled=model is None,
        )

    with c_dl:
        if has_result:
            st.download_button(
                "Download PNG",
                data=st.session_state["png_bytes"],
                file_name=f"super_res_{uploaded_file.name.rsplit('.', 1)[0]}.png",
                mime="image/png",
                width="stretch",
            )

    if run:
        with st.spinner("Reconstructing detail…"):
            try:
                output_image, _ = generate_super_resolution(
                    model, device, processed_image, make_square=False, max_size=None
                )
                heatmap_image, heatmap_overlay, heatmap_stats = enhancement_heatmap(
                    processed_image, output_image
                )
                before = processed_image.resize(output_image.size, Image.BICUBIC)
                cmp_html, cmp_height = build_compare_html(before, output_image)

                st.session_state["output_image"] = output_image
                st.session_state["heatmap_image"] = heatmap_image
                st.session_state["heatmap_overlay"] = heatmap_overlay
                st.session_state["heatmap_stats"] = heatmap_stats
                st.session_state["processed_input"] = processed_image
                st.session_state["cmp_html"] = cmp_html
                st.session_state["cmp_height"] = cmp_height
                st.session_state["png_bytes"] = image_to_bytes(output_image)
                st.session_state["input_signature"] = input_signature
                st.rerun()
            except Exception as e:
                st.error(f"Processing failed: {e}")

    # ---- Stage
    with st.container(border=True):
        if not has_result:
            st.image(processed_image, width="stretch")
        else:
            output_image = st.session_state["output_image"]
            if layer == "Compare":
                components.html(st.session_state["cmp_html"], height=st.session_state["cmp_height"])
            elif layer == "Enhanced":
                st.image(output_image, width="stretch")
            elif layer == "Heatmap":
                st.image(st.session_state["heatmap_image"], width="stretch")
                st.markdown(
                    '<div class="legend"><span>Less change</span><div class="bar"></div><span>More change</span>'
                    '<span>· vs. bicubic resize</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.image(st.session_state["heatmap_overlay"], width="stretch")

    # ---- Status bar (Google Earth style readout)
    items = [
        ("Source", f"{original_image.size[0]} × {original_image.size[1]}"),
        ("Model input", f"{processed_image.size[0]} × {processed_image.size[1]}"),
        ("Output", f"{processed_image.size[0] * SCALE} × {processed_image.size[1] * SCALE}"),
        ("Device", device_label),
    ]
    if has_result:
        stats = st.session_state["heatmap_stats"]
        items += [
            ("Mean change", f"{stats['mean_change'] * 100:.2f}%"),
            ("Max change", f"{stats['max_change'] * 100:.2f}%"),
            ("High-change area", f"{stats['high_change_area_%']:.1f}%"),
        ]
    status_bar(items)

    notes = []
    if auto_resize and max(original_image.size) > max_size:
        notes.append("resized to fit the size limit")
    if make_square and original_image.size[0] != original_image.size[1]:
        notes.append(f"made square ({square_method})")
    if notes:
        st.caption("Preprocessing: " + ", ".join(notes) + ".")

st.markdown(
    '<div class="app-footer">Final Year Project · ESRGAN · PyTorch &amp; Streamlit</div>',
    unsafe_allow_html=True,
)
