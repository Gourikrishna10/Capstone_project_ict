# Capstone_project_ict
Developed a deep learning-based framework to enhance the resolution of low-resolution satellite images using ESRGAN. The proposed approach aims to combine image super-resolution with uncertainty quantification through techniques such as Monte Carlo Dropout or Bayesian methods, generating uncertainty heatmaps to indicate the reliability of reconstructed details. The project focuses on applications such as disaster management, agricultural monitoring, and urban planning, using satellite imagery datasets like SpaceNet and Sentinel-2.

# dataset
https://www.kaggle.com/datasets/sabermalek/spacenetsi/data

# 🛰️ Satellite Image Super-Resolution using ESRGAN

A professional web application for enhancing satellite images using Enhanced Super-Resolution GAN (ESRGAN).

## 🎯 Features

- **4x Upscaling**: Enhance low-resolution satellite images with 4x super-resolution
- **ESRGAN Architecture**: Uses 16 RRDB blocks with 64 filters for high-quality results
- **User-Friendly Interface**: Drag-and-drop file upload with real-time preview
- **Automatic Device Detection**: Automatically uses GPU if available, falls back to CPU
- **Download Support**: Save enhanced high-resolution images directly
- **Professional UI**: Clean, modern interface built with Streamlit

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- Streamlit
- PIL/Pillow
- NumPy

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Model Files

Ensure these files are in the project directory:
- `model_code.py` - Contains the Generator, RRDB, and ResidualDenseBlock classes
- `generator_epoch_50.pth` - Pre-trained model weights

### 3. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## 📖 Usage Guide

1. **Upload Image**: Click "Browse files" or drag-and-drop a satellite image (JPG, PNG, or TIF)
2. **Preview**: View the original low-resolution image on the left
3. **Generate**: Click "Generate Super-Resolution" to enhance the image
4. **Download**: Download the high-resolution result using the download button

## 🏗️ Project Structure

```
21_GeoUpscale/
├── app.py                      # Main Streamlit application
├── model_code.py               # ESRGAN model architecture
├── generator_epoch_50.pth      # Pre-trained model weights (50 epochs)
├── generator_epoch_200.pth     # Pre-trained model weights (200 epochs)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── colab_files/
    ├── Stellar.ipynb           # Training notebook (50 epochs)
    └── Stellar_200.ipynb       # Training notebook (200 epochs)
```

## 🔧 Model Architecture

- **Model**: ESRGAN (Enhanced Super-Resolution GAN)
- **Generator**: Residual-in-Residual Dense Block (RRDB) architecture
- **Blocks**: 16 RRDB blocks
- **Filters**: 64 feature channels
- **Upscale Factor**: 4x (2x → 2x)
- **Input/Output**: RGB images (3 channels)

## 🧠 Model Training

The model was trained using Google Colab with the following configuration:

### Training Notebooks

- **[Stellar.ipynb](colab_files/Stellar.ipynb)**: Initial training for 50 epochs
- **[Stellar_200.ipynb](colab_files/Stellar_200.ipynb)**: Extended training for 200 epochs

### Training Details

- **Dataset**: SpaceNet Satellite Imagery (from Kaggle)[https://www.kaggle.com/datasets/sabermalek/spacenetsi/data]
- **Training Size**: 256x256 HR images, 64x64 LR inputs (4x downsampling)
- **Loss Functions**:
  - Pixel Loss (L1): Content similarity
  - Perceptual Loss (VGG19): Feature/texture matching
  - Adversarial Loss: GAN training
- **Optimizers**: Adam (lr=1e-4, betas=(0.9, 0.999))
- **Metrics**:
  - PSNR (Peak Signal-to-Noise Ratio)
  - SSIM (Structural Similarity Index)

### Available Model Weights

- `generator_epoch_50.pth`: Model trained for 50 epochs (default)
- `generator_epoch_200.pth`: Model trained for 200 epochs (extended)

## 💡 Technical Details

### Image Processing Pipeline

1. **Preprocessing**:
   - Convert PIL image to RGB (if needed)
   - Normalize pixel values to [0, 1]
   - Convert to PyTorch tensor
   - Add batch dimension

2. **Model Inference**:
   - Forward pass through Generator
   - 4x upscaling using interpolation layers

3. **Postprocessing**:
   - Clamp output to [0, 1]
   - Convert to NumPy array
   - Scale to [0, 255] and convert to uint8
   - Convert back to PIL Image

### Performance Optimization

- `@st.cache_resource` decorator for model loading (loaded only once)
- Automatic GPU detection and utilization
- Efficient tensor operations with PyTorch
- No-gradient context for inference (`torch.no_grad()`)

## 🎓 Final Year Project

This application is part of a Final Year Project on "Satellite Image Super-Resolution using ESRGAN".

### Repository Contents

- **Application**: Ready-to-use Streamlit web interface ([app.py](app.py))
- **Model Architecture**: ESRGAN implementation ([model_code.py](model_code.py))
- **Training Code**: Complete training notebooks in [colab_files/](colab_files/)
- **Pre-trained Weights**: Models trained for 50 and 200 epochs
- **Documentation**: Comprehensive guides and references

### Training Code

The complete model training code is available in the `colab_files/` directory:

1. **Stellar.ipynb**: Full training pipeline (50 epochs)
   - Data loading and preprocessing
   - Generator and Discriminator training
   - Loss calculations and optimization
   - Metrics evaluation (PSNR, SSIM)
   - Edge detection analysis

2. **Stellar_200.ipynb**: Extended training (200 epochs)
   - Checkpoint resumption
   - Extended training for improved quality
   - Advanced metrics and visualization

Both notebooks include:
- Dataset download from Kaggle (SpaceNet)
- Complete ESRGAN architecture implementation
- Training loop with visualization
- Model checkpointing and saving
- Inference testing and metrics calculation

### Key Objectives

- Enhance low-resolution satellite imagery
- Preserve fine details and textures
- Provide practical tool for image analysis
- Demonstrate deep learning in remote sensing

## 📝 License

This project is for academic purposes as part of a Final Year Project.

## 🙏 Acknowledgments

- ESRGAN paper and architecture
- PyTorch framework
- Streamlit for rapid web development

---

**Developed with PyTorch & Streamlit | 2026**