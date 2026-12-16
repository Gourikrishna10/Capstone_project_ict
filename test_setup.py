"""
Test script to verify the ESRGAN model and app components
Run this before launching the Streamlit app to ensure everything is set up correctly
"""

import os
import sys
import torch
from PIL import Image
import numpy as np

def check_file_exists(filepath, description):
    """Check if a required file exists"""
    if os.path.exists(filepath):
        print(f"✅ {description}: Found at {filepath}")
        return True
    else:
        print(f"❌ {description}: NOT FOUND at {filepath}")
        return False

def check_model_loading():
    """Test model loading"""
    try:
        from model_code import ResidualDenseBlock, RRDB, Generator
        print("✅ Successfully imported model classes")
        
        # Try to instantiate the model
        model = Generator(in_channels=3, num_filters=64, num_blocks=16)
        print("✅ Successfully instantiated Generator model")
        
        # Try to load weights
        if os.path.exists('generator_epoch_50.pth'):
            checkpoint = torch.load('generator_epoch_50.pth', map_location='cpu')
            model.load_state_dict(checkpoint)
            print("✅ Successfully loaded model weights")
            
            # Set to eval mode
            model.eval()
            print("✅ Model set to evaluation mode")
            
            return True
        else:
            print("⚠️ Model weights file not found")
            return False
            
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return False

def test_inference():
    """Test model inference with a dummy image"""
    try:
        from model_code import Generator
        
        # Create dummy input (3x64x64 RGB image)
        dummy_input = torch.randn(1, 3, 64, 64)
        print("✅ Created dummy input tensor (1, 3, 64, 64)")
        
        # Initialize model
        model = Generator(in_channels=3, num_filters=64, num_blocks=16)
        
        # Try inference
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✅ Inference successful! Output shape: {output.shape}")
        print(f"   Input: {dummy_input.shape} → Output: {output.shape}")
        print(f"   Upscale factor: {output.shape[-1] // dummy_input.shape[-1]}x")
        
        return True
        
    except Exception as e:
        print(f"❌ Inference test failed: {str(e)}")
        return False

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = {
        'streamlit': 'Streamlit',
        'torch': 'PyTorch',
        'PIL': 'Pillow',
        'numpy': 'NumPy'
    }
    
    all_installed = True
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {name} is installed")
        except ImportError:
            print(f"❌ {name} is NOT installed")
            all_installed = False
    
    return all_installed

def main():
    """Run all checks"""
    print("=" * 60)
    print("🔍 ESRGAN Super-Resolution - Setup Verification")
    print("=" * 60)
    print()
    
    print("📦 Checking Dependencies...")
    print("-" * 60)
    deps_ok = check_dependencies()
    print()
    
    print("📁 Checking Required Files...")
    print("-" * 60)
    files_ok = True
    files_ok &= check_file_exists('model_code.py', 'Model Architecture')
    files_ok &= check_file_exists('generator_epoch_50.pth', 'Model Weights')
    files_ok &= check_file_exists('app.py', 'Streamlit App')
    print()
    
    print("🔧 Testing Model Loading...")
    print("-" * 60)
    model_ok = check_model_loading()
    print()
    
    print("🧪 Testing Model Inference...")
    print("-" * 60)
    inference_ok = test_inference()
    print()
    
    print("=" * 60)
    print("📊 VERIFICATION SUMMARY")
    print("=" * 60)
    
    results = {
        "Dependencies": deps_ok,
        "Required Files": files_ok,
        "Model Loading": model_ok,
        "Inference Test": inference_ok
    }
    
    for check, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{check:20s}: {status}")
    
    print()
    
    if all(results.values()):
        print("🎉 All checks passed! You're ready to run the application.")
        print("\nTo start the app, run:")
        print("    streamlit run app.py")
    else:
        print("⚠️ Some checks failed. Please fix the issues above before running the app.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
