import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import io
from model_code import ResidualDenseBlock, RRDB, Generator

# Page Configuration

st.set_page_config(
    page_title="Satellite Image Super-Resolution",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Body CSS

st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 8px;
        border: none;
        font-size: 16px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .upload-text {
        text-align: center;
        color: #666;
    }
    h1 {
        color: #2c3e50;
        border-bottom: 3px solid #4CAF50;
        padding-bottom: 10px;
    }
    h2 {
        color: #34495e;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #4CAF50;
    }
    </style>
    """, unsafe_allow_html=True)


# Model Loading with Caching

@st.cache_resource
def load_model():
    """Load the ESRGAN Generator model with caching to prevent reloading."""
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize Generator
    model = Generator(in_channels=3, num_filters=64, num_blocks=16)
    
    # Load trained weights
    try:
        checkpoint = torch.load('generator_epoch_200.pth', map_location=device)
        model.load_state_dict(checkpoint)
        st.sidebar.success(f"✅ Model loaded successfully on {device.type.upper()}")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading model: {str(e)}")
        return None, None
    
    # Set to evaluation mode
    model.eval()
    model.to(device)
    
    return model, device


# Image Processing Functions

def preprocess_image(image, make_square=False, square_method='pad', max_size=None):
    """Convert PIL image to normalized tensor.
    
    Args:
        image: PIL Image
        make_square: If True, convert to square image
        square_method: 'pad' (add borders), 'crop' (center crop), or 'resize' (stretch)
        max_size: If set, resize images larger than this to max_size (maintains aspect ratio)
    """
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize large images for performance
    if max_size is not None:
        w, h = image.size
        if max(w, h) > max_size:
            # Calculate new size maintaining aspect ratio
            if w > h:
                new_w = max_size
                new_h = int(h * max_size / w)
            else:
                new_h = max_size
                new_w = int(w * max_size / h)
            image = image.resize((new_w, new_h), Image.BICUBIC)
    
    # Make square if requested
    if make_square:
        w, h = image.size
        if w != h:
            if square_method == 'pad':
                # Pad to square (maintains aspect ratio)
                max_dim = max(w, h)
                new_image = Image.new('RGB', (max_dim, max_dim), (0, 0, 0))
                paste_x = (max_dim - w) // 2
                paste_y = (max_dim - h) // 2
                new_image.paste(image, (paste_x, paste_y))
                image = new_image
            elif square_method == 'crop':
                # Center crop to square
                min_dim = min(w, h)
                left = (w - min_dim) // 2
                top = (h - min_dim) // 2
                image = image.crop((left, top, left + min_dim, top + min_dim))
            elif square_method == 'resize':
                # Resize to square (may distort)
                max_dim = max(w, h)
                image = image.resize((max_dim, max_dim), Image.BICUBIC)
    
    # Convert to numpy array and normalize to [0, 1]
    img_array = np.array(image).astype(np.float32) / 255.0
    
    # Convert to tensor: (H, W, C) -> (C, H, W)
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
    
    # Add batch dimension: (C, H, W) -> (1, C, H, W)
    img_tensor = img_tensor.unsqueeze(0)
    
    return img_tensor, image

def postprocess_image(tensor):
    """Convert tensor back to PIL image."""
    # Remove batch dimension: (1, C, H, W) -> (C, H, W)
    img_tensor = tensor.squeeze(0)
    
    # Clamp values to [0, 1]
    img_tensor = torch.clamp(img_tensor, 0, 1)
    
    # Convert to numpy: (C, H, W) -> (H, W, C)
    img_array = img_tensor.permute(1, 2, 0).cpu().numpy()
    
    # Scale to [0, 255] and convert to uint8
    img_array = (img_array * 255).astype(np.uint8)
    
    # Convert to PIL Image
    pil_image = Image.fromarray(img_array)
    
    return pil_image

def generate_super_resolution(model, device, input_image, make_square=False, square_method='pad', max_size=None):
    """Generate super-resolution image using the model.
    
    Args:
        model: The Generator model
        device: torch device
        input_image: PIL Image
        make_square: Whether to convert to square
        square_method: Method for square conversion
        max_size: Maximum input size before resizing
    
    Returns:
        output_image: Enhanced PIL Image
        processed_input: The actual input used (after square conversion if applied)
    """
    # Preprocess
    img_tensor, processed_input = preprocess_image(input_image, make_square, square_method, max_size)
    img_tensor = img_tensor.to(device)
    
    # Run inference
    with torch.no_grad():
        output_tensor = model(img_tensor)
    
    # Postprocess
    output_image = postprocess_image(output_tensor)
    
    return output_image, processed_input

def image_to_bytes(image):
    """Convert PIL image to bytes for download."""
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    return buf.getvalue()


# Sidebar
st.sidebar.title("🛰️ Satellite Image Super-Resolution")
st.sidebar.markdown("### Final Year Project")
st.sidebar.markdown("---")

st.sidebar.markdown("""
<div class="info-box">
<h4>About This Project</h4>
<p>This application uses <b>ESRGAN (Enhanced Super-Resolution GAN)</b> to upscale satellite images by <b>4x</b> while preserving fine details and textures.</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📖 Usage Guide")
st.sidebar.markdown("""
1. **Upload** a low-resolution satellite image (JPG, PNG, or TIF)
2. **Preview** the original image
3. Click **"Generate Super-Resolution"** to enhance
4. **Download** the high-resolution result
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔧 Model Configuration")
st.sidebar.markdown(f"""
- **Architecture:** ESRGAN
- **Filters:** 64
- **RRDB Blocks:** 16
- **Upscale Factor:** 4x
- **Weights:** generator_epoch_200.pth
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Processing Options")

# Square conversion options
make_square = st.sidebar.checkbox(
    "Convert to Square",
    value=False,
    help="Model was trained on square images. Enable for potentially better results."
)

if make_square:
    square_method = st.sidebar.radio(
        "Square Method:",
        options=['pad', 'crop', 'resize'],
        index=0,
        help="pad: Add black borders\ncrop: Center crop\nresize: Stretch to square"
    )
else:
    square_method = 'pad'  # Default (won't be used)

# Auto-resize large images for performance
auto_resize = st.sidebar.checkbox(
    "Auto-resize Large Images",
    value=True,
    help="Resize images larger than 512px for faster processing (recommended for CPU)"
)

if auto_resize:
    max_size = st.sidebar.slider(
        "Max Input Size:",
        min_value=64,
        max_value=512,
        value=256,
        step=64,
        help="Images larger than this will be resized before processing"
    )
else:
    max_size = None

# Load model
model, device = load_model()

#
# Main Application
st.title("🛰️ Satellite Image Super-Resolution using ESRGAN")
st.markdown("### Transform low-resolution satellite imagery into high-resolution details")
st.markdown("---")

# File uploader
uploaded_file = st.file_uploader(
    "📁 Upload a Satellite Image",
    type=['jpg', 'jpeg', 'png', 'tif', 'tiff'],
    help="Upload a low-resolution satellite image to enhance"
)

if uploaded_file is not None:
    # Load the uploaded image
    original_image = Image.open(uploaded_file)
    
    # Preprocess the image to show what will actually be sent to the model
    _, processed_display_image = preprocess_image(
        original_image, 
        make_square=make_square, 
        square_method=square_method,
        max_size=max_size if auto_resize else None
    )
    
    # Display original image info
    st.markdown("### 📊 Image Information")
    col_info1, col_info2, col_info3 = st.columns(3)
    
    with col_info1:
        st.info(f"**Original Size:** {original_image.size[0]} x {original_image.size[1]}")
    
    with col_info2:
        st.info(f"**Model Input:** {processed_display_image.size[0]} x {processed_display_image.size[1]}")
    
    with col_info3:
        st.info(f"**Output Size:** {processed_display_image.size[0]*4} x {processed_display_image.size[1]*4}")
    
    # Show transformation info if image was modified
    if (original_image.size != processed_display_image.size or 
        (make_square and original_image.size[0] != original_image.size[1])):
        transform_info = []
        
        if auto_resize and max(original_image.size) > max_size:
            transform_info.append(f"🔧 Resized: {original_image.size[0]}x{original_image.size[1]} → {processed_display_image.size[0]}x{processed_display_image.size[1]}")
        
        if make_square and original_image.size[0] != original_image.size[1]:
            if transform_info:  # Already showed resize
                transform_info.append(f"📐 Converted to square using '{square_method}' method")
            else:
                transform_info.append(f"📐 Converted to square using '{square_method}': {original_image.size[0]}x{original_image.size[1]} → {processed_display_image.size[0]}x{processed_display_image.size[1]}")
        
        if transform_info:
            st.info("  \n".join(transform_info))
    
    st.markdown("---")
    
    # Create two columns for before/after
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🖼️ Model Input (Preprocessed)")
        st.image(processed_display_image, width='stretch', 
                caption=f"Input to Model: {processed_display_image.size[0]}x{processed_display_image.size[1]}")
        
        # Show original in expander if it was modified
        if original_image.size != processed_display_image.size:
            with st.expander("👁️ View Original Uploaded Image"):
                st.image(original_image, width='stretch',
                        caption=f"Original: {original_image.size[0]}x{original_image.size[1]}")
    
    with col2:
        st.markdown("### ✨ Enhanced (High Resolution)")
        
        # Placeholder for output
        output_placeholder = st.empty()
        
        # Check if model loaded successfully
        if model is None:
            st.error("⚠️ Model not loaded. Please check if 'generator_epoch200.pth' exists.")
        else:
            # Generate button
            if st.button("🚀 Generate Super-Resolution", type="primary"):
                with st.spinner("🔄 Processing... This may take a few moments"):
                    try:
                        # Show warning for large images
                        if max(processed_display_image.size) > 512 and not auto_resize:
                            st.warning("⚠️ Large image detected. Processing may take several minutes on CPU.")
                        
                        # Generate super-resolution image
                        # Use the already-processed display image to avoid reprocessing
                        output_image, _ = generate_super_resolution(
                            model, device, processed_display_image, 
                            make_square=False, square_method='pad',  # Already processed
                            max_size=None  # Already resized
                        )
                        
                        # Store in session state for download
                        st.session_state['output_image'] = output_image
                        st.session_state['processed_input'] = processed_display_image
                        
                        # Display the output
                        output_placeholder.image(
                            output_image,
                            width='stretch',
                            caption=f"Output: {output_image.size[0]}x{output_image.size[1]}"
                        )
                        
                        st.success("✅ Super-resolution generation complete!")
                        
                    except Exception as e:
                        st.error(f"❌ Error during processing: {str(e)}")
            
            # Download button (appears if image was generated)
            if 'output_image' in st.session_state:
                output_image = st.session_state['output_image']
                
                # Create download button
                img_bytes = image_to_bytes(output_image)
                st.download_button(
                    label="⬇️ Download High-Resolution Image",
                    data=img_bytes,
                    file_name=f"super_res_{uploaded_file.name.split('.')[0]}.png",
                    mime="image/png"
                )

else:
    # Show placeholder when no file is uploaded
    st.info("👆 Please upload a satellite image to get started")
    
    # Show sample instructions
    st.markdown("---")
    st.markdown("### 🎯 What to Expect")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h4>📤 Input</h4>
        <p>Low-resolution satellite images with details that need enhancement</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>⚙️ Processing</h4>
        <p>ESRGAN model upscales by 4x while preserving textures and fine details</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-box">
        <h4>📥 Output</h4>
        <p>High-resolution image with enhanced clarity and sharper features</p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🎓 Final Year Project: Satellite Image Super-Resolution using ESRGAN</p>
    <p>Powered by PyTorch & Streamlit | 2026</p>
</div>
""", unsafe_allow_html=True)
