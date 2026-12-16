"""
Quick inference test to measure actual processing time
"""
import torch
import time
from PIL import Image
import numpy as np
from model_code import Generator

print("=" * 60)
print("INFERENCE SPEED TEST")
print("=" * 60)

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'\n📱 Device: {device.type.upper()}')

model = Generator(in_channels=3, num_filters=64, num_blocks=16)
checkpoint = torch.load('generator_epoch_50.pth', map_location=device)
model.load_state_dict(checkpoint)
model.eval()
model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f'🧮 Total parameters: {total_params:,}')
print(f'💾 Model size: ~{total_params * 4 / (1024**2):.1f} MB')

# Test with realistic image sizes
test_cases = [
    (64, 64, "Tiny"),
    (128, 128, "Small"),
    (256, 256, "Medium"),
    (512, 512, "Large"),
]

print("\n" + "=" * 60)
print("INFERENCE TIMING (CPU-based)")
print("=" * 60)
print(f"{'Input Size':<15} {'Output Size':<15} {'Time (avg)':<15} {'Description'}")
print("-" * 60)

for h, w, desc in test_cases:
    # Create dummy input
    dummy_input = torch.randn(1, 3, h, w).to(device)
    
    # Warmup run
    with torch.no_grad():
        _ = model(dummy_input)
    
    # Timed runs (average of 3)
    times = []
    for _ in range(3):
        start = time.time()
        with torch.no_grad():
            output = model(dummy_input)
        times.append(time.time() - start)
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    
    print(f'{h}x{w:<10} {output.shape[2]}x{output.shape[3]:<10} '
          f'{avg_time:>6.2f}s       {desc}')

print("-" * 60)
print("\n⚠️  IMPORTANT:")
print("   - These times are on CPU (MacBook)")
print("   - GPU would be 10-50x faster")
print("   - For 512x512 input, expect ~30-60 seconds on CPU")
print("   - Consider resizing large images to 256-512px for better UX")
print("\n" + "=" * 60)
