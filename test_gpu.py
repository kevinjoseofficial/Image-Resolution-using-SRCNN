"""
Quick GPU Detection and Performance Test for PyTorch
Run this to check if your GPU is available for training
"""

import torch
import time

print("\n" + "="*70)
print(" "*20 + "PYTORCH GPU DETECTION TEST")
print("="*70)

# 1. PyTorch Version
print("\n📦 PyTorch Information:")
print(f"   Version: {torch.__version__}")
print(f"   CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   CUDA Version: {torch.version.cuda}")

# 2. GPU Detection
print("\n🔍 GPU Detection:")
if torch.cuda.is_available():
    print(f"   ✅ GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"   Device Count: {torch.cuda.device_count()}")
    print(f"   Current Device: {torch.cuda.current_device()}")
    print(f"   Device Name: {torch.cuda.get_device_name(0)}")
    
    # Memory info
    total_memory = torch.cuda.get_device_properties(0).total_memory
    print(f"   Total Memory: {total_memory / 1e9:.2f} GB")
    
    print("   ℹ️  Training will use GPU (MUCH FASTER!)")
else:
    print("   ❌ No GPU detected")
    print("   ℹ️  Training will use CPU (slower but works fine)")

# 3. Available Devices
print("\n💻 All Available Devices:")
print(f"   CPU: Available")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")

# 4. Quick Performance Test
print("\n⚡ Performance Test:")
print("   Running matrix multiplication benchmark...")

# Create test data
size = 5000
device_cpu = torch.device('cpu')

matrix_a = torch.randn(size, size)
matrix_b = torch.randn(size, size)

# CPU Test
print("\n   Testing CPU:")
start = time.time()
result = torch.matmul(matrix_a, matrix_b)
cpu_time = time.time() - start
print(f"   CPU Time: {cpu_time:.4f} seconds")

# GPU Test (if available)
if torch.cuda.is_available():
    print("\n   Testing GPU:")
    device_gpu = torch.device('cuda')
    
    matrix_a_gpu = torch.randn(size, size, device=device_gpu)
    matrix_b_gpu = torch.randn(size, size, device=device_gpu)
    
    # Warm up
    _ = torch.matmul(matrix_a_gpu, matrix_b_gpu)
    torch.cuda.synchronize()
    
    start = time.time()
    result = torch.matmul(matrix_a_gpu, matrix_b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"   GPU Time: {gpu_time:.4f} seconds")
    
    speedup = cpu_time / gpu_time
    print(f"\n   🚀 GPU is {speedup:.1f}x faster than CPU!")
else:
    print("\n   GPU not available for testing")

# 5. Memory Info (if GPU available)
if torch.cuda.is_available():
    print("\n💾 GPU Memory Information:")
    allocated = torch.cuda.memory_allocated(0) / 1e9
    reserved = torch.cuda.memory_reserved(0) / 1e9
    print(f"   Allocated Memory: {allocated:.2f} GB")
    print(f"   Reserved Memory: {reserved:.2f} GB")

# 6. Recommendations
print("\n" + "="*70)
print(" "*25 + "RECOMMENDATIONS")
print("="*70)

if torch.cuda.is_available():
    print("\n✅ GPU DETECTED - You're all set for fast training!")
    print("\n   Training Speed Estimate:")
    print("   - 1000 images, 200 epochs: ~5-15 minutes")
    print("   - You can use larger batch sizes (8-16)")
    print("   - You can train with more epochs (200+)")
    print("\n   Optimization Tips:")
    print("   - Close other GPU-intensive applications")
    print("   - Monitor GPU temperature (keep below 85°C)")
    print("   - Use batch size 8-16 for 6GB GPU")
else:
    print("\n⚠️  NO GPU DETECTED - Training will use CPU")
    print("\n   Training Speed Estimate:")
    print("   - 1000 images, 200 epochs: ~1-3 hours")
    print("   - Use batch size 2-4 for stability")
    print("\n   To Enable GPU (if you have NVIDIA GPU):")
    print("   1. Check nvidia-smi works")
    print("   2. Run: conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia")
    print("   3. Restart and run this test again")
    print("\n   CPU Training is Still Fine:")
    print("   - Results are identical to GPU")
    print("   - Just takes longer")
    print("   - Perfectly acceptable for this project")

print("\n" + "="*70)
print("\n💡 TIP: Run 'python train_srcnn.py' to start training!")
print("   The script will automatically use GPU if available.\n")
