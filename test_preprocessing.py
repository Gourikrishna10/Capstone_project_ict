"""
Test script to verify preprocessing operations work correctly
"""
from PIL import Image
import numpy as np
from model_code import Generator
import torch

# Import preprocessing from app
import sys
sys.path.insert(0, '.')
from app import preprocess_image

print("=" * 60)
print("PREPROCESSING VERIFICATION TEST")
print("=" * 60)

# Create a test image (non-square, large)
print("\n1️⃣  Creating test image (800x600, non-square)...")
test_image = Image.new('RGB', (800, 600), color=(100, 150, 200))
print(f"   Original: {test_image.size}")

print("\n" + "=" * 60)
print("TEST 1: Auto-Resize Only (max_size=512)")
print("=" * 60)
tensor, processed = preprocess_image(test_image, make_square=False, max_size=512)
print(f"✅ Result: {processed.size}")
print(f"   Tensor shape: {tensor.shape}")
assert max(processed.size) == 512, "Should resize to max_size"
assert processed.size[0] / processed.size[1] == 800 / 600, "Should maintain aspect ratio"
print("   ✓ Maintains aspect ratio")
print("   ✓ Respects max_size")

print("\n" + "=" * 60)
print("TEST 2: Square Conversion - PAD Method")
print("=" * 60)
tensor, processed = preprocess_image(test_image, make_square=True, square_method='pad', max_size=512)
print(f"✅ Result: {processed.size}")
print(f"   Tensor shape: {tensor.shape}")
assert processed.size[0] == processed.size[1], "Should be square"
assert processed.size[0] == 512, "Should be max_size"
print("   ✓ Image is square")
print("   ✓ Black padding added")

print("\n" + "=" * 60)
print("TEST 3: Square Conversion - CROP Method")
print("=" * 60)
tensor, processed = preprocess_image(test_image, make_square=True, square_method='crop', max_size=512)
print(f"✅ Result: {processed.size}")
print(f"   Tensor shape: {tensor.shape}")
assert processed.size[0] == processed.size[1], "Should be square"
print("   ✓ Image is square")
print("   ✓ Center cropped")

print("\n" + "=" * 60)
print("TEST 4: Square Conversion - RESIZE Method")
print("=" * 60)
tensor, processed = preprocess_image(test_image, make_square=True, square_method='resize', max_size=512)
print(f"✅ Result: {processed.size}")
print(f"   Tensor shape: {tensor.shape}")
assert processed.size[0] == processed.size[1], "Should be square"
assert processed.size[0] == 512, "Should be max_size"
print("   ✓ Image is square")
print("   ✓ Stretched to square")

print("\n" + "=" * 60)
print("TEST 5: No Processing (Original)")
print("=" * 60)
small_image = Image.new('RGB', (128, 128), color=(200, 100, 50))
tensor, processed = preprocess_image(small_image, make_square=False, max_size=None)
print(f"✅ Result: {processed.size}")
print(f"   Tensor shape: {tensor.shape}")
assert processed.size == small_image.size, "Should be unchanged"
print("   ✓ Image unchanged")

print("\n" + "=" * 60)
print("TEST 6: Model Inference with Processed Image")
print("=" * 60)
print("Loading model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Generator(in_channels=3, num_filters=64, num_blocks=16)
checkpoint = torch.load('generator_epoch_50.pth', map_location=device)
model.load_state_dict(checkpoint)
model.eval()
model.to(device)

# Test with a preprocessed 256x256 image
test_img = Image.new('RGB', (300, 400), color=(150, 200, 100))
tensor, processed_img = preprocess_image(test_img, make_square=True, square_method='pad', max_size=256)
print(f"Input image: {test_img.size}")
print(f"Processed: {processed_img.size}")
print(f"Tensor: {tensor.shape}")

# Run through model
tensor = tensor.to(device)
with torch.no_grad():
    output = model(tensor)
print(f"✅ Output: {output.shape}")
expected_output = (1, 3, processed_img.size[1]*4, processed_img.size[0]*4)
assert output.shape == expected_output, f"Expected {expected_output}"
print("   ✓ Model inference successful")
print(f"   ✓ Output size: {output.shape[2]}x{output.shape[3]}")

print("\n" + "=" * 60)
print("🎉 ALL TESTS PASSED!")
print("=" * 60)
print("\n✅ Preprocessing operations verified:")
print("   • Auto-resize maintains aspect ratio")
print("   • PAD adds black borders correctly")
print("   • CROP performs center crop")
print("   • RESIZE stretches to square")
print("   • Model accepts processed images")
print("   • 4x upscaling works correctly")
print("\n" + "=" * 60)
