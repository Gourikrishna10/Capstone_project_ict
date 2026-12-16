"""
Test inference speed to identify bottlenecks
"""
import torch
import time
from model_code import Generator

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

model = Generator(in_channels=3, num_filters=64, num_blocks=16)
checkpoint = torch.load('generator_epoch_50.pth', map_location=device)
model.load_state_dict(checkpoint)
model.eval()
model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f'Total parameters: {total_params:,}')
print(f'Model size: ~{total_params * 4 / (1024**2):.1f} MB')

# Test inference speed with different sizes
test_sizes = [(64, 64), (128, 128), (256, 256)]

print("\nInference Speed Test:")
print("-" * 50)

for h, w in test_sizes:
    dummy_input = torch.randn(1, 3, h, w).to(device)
    
    # Warmup
    with torch.no_grad():
        _ = model(dummy_input)
    
    # Time it (average of 3 runs)
    times = []
    for _ in range(3):
        start = time.time()
        with torch.no_grad():
            output = model(dummy_input)
        times.append(time.time() - start)
    
    avg_time = sum(times) / len(times)
    print(f'{h:3d}x{w:3d} -> {output.shape[2]:4d}x{output.shape[3]:4d}: {avg_time:.2f}s (avg)')

print("-" * 50)
print("\nNote: Times are on CPU. GPU would be 10-50x faster.")
