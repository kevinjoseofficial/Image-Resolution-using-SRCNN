
import os
import sys

def print_header(text):
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def check_mark(condition):
    return "✅" if condition else "❌"

def check_python_version():
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print(f"{check_mark(True)} Python version is compatible")
        return True
    else:
        print(f"{check_mark(False)} Python 3.8+ required")
        return False

def check_packages():
    print_header("Checking Required Packages")
    packages = [
        'torch',           # Changed from tensorflow
        'torchvision',     # Changed from keras
        'numpy',
        'cv2',
        'matplotlib',
        'sklearn',
        'skimage',
        'PIL',
        'flask',
        'flask_cors'
    ]
    
    missing = []
    for package in packages:
        try:
            if package == 'cv2':
                __import__('cv2')
            elif package == 'sklearn':
                __import__('sklearn')
            elif package == 'skimage':
                __import__('skimage')
            elif package == 'PIL':
                __import__('PIL')
            else:
                __import__(package)
            print(f"{check_mark(True)} {package}")
        except ImportError:
            print(f"{check_mark(False)} {package} - NOT INSTALLED")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Run: conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia")
        return False
    else:
        print(f"\n✅ All packages installed!")
        return True

def check_file_structure():
    print_header("Checking File Structure")
    
    required_files = {
        'train_srcnn.py': 'Training script',
        'app.py': 'Flask backend',
        'requirements.txt': 'Dependencies list',
        'templates/index.html': 'Web interface'
    }
    
    all_present = True
    for file_path, description in required_files.items():
        exists = os.path.exists(file_path)
        print(f"{check_mark(exists)} {file_path:<25} ({description})")
        if not exists:
            all_present = False
    
    return all_present

def check_dataset():
    print_header("Checking Dataset")
    
    lr_path = 'dataset/low_res'
    hr_path = 'dataset/high_res'
    
    lr_exists = os.path.exists(lr_path)
    hr_exists = os.path.exists(hr_path)
    
    print(f"{check_mark(lr_exists)} Low resolution folder: {lr_path}")
    print(f"{check_mark(hr_exists)} High resolution folder: {hr_path}")
    
    if lr_exists:
        lr_files = [f for f in os.listdir(lr_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        print(f"   Found {len(lr_files)} images in low_res")
        if len(lr_files) == 0:
            print(f"   ⚠️  No images found! Please add images to {lr_path}")
    
    if hr_exists:
        hr_files = [f for f in os.listdir(hr_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        print(f"   Found {len(hr_files)} images in high_res")
        if len(hr_files) == 0:
            print(f"   ⚠️  No images found! Please add images to {hr_path}")
    
    return lr_exists and hr_exists

def check_model():
    print_header("Checking Trained Model")
    
    model_files = ['srcnn_best.pth', 'srcnn_final.pth']  # Changed from .h5 to .pth
    found = False
    
    for model_file in model_files:
        if os.path.exists(model_file):
            size_mb = os.path.getsize(model_file) / (1024 * 1024)
            print(f"{check_mark(True)} {model_file} found ({size_mb:.2f} MB)")
            found = True
            break
    
    if not found:
        print(f"{check_mark(False)} No trained model found")
        print("   ℹ️  Run 'python train_srcnn_pytorch.py' to train the model")
    
    return found

def test_imports():
    print_header("Testing Critical Imports")
    
    tests = [
        ("TensorFlow", "import tensorflow as tf; print(f'   Version: {tf.__version__}')"),
        ("Keras", "import keras; print(f'   Version: {keras.__version__}')"),
        ("OpenCV", "import cv2; print(f'   Version: {cv2.__version__}')"),
        ("Flask", "import flask; print(f'   Version: {flask.__version__}')"),
    ]
    
    all_passed = True
    for name, code in tests:
        try:
            exec(code)
            print(f"{check_mark(True)} {name} imports successfully")
        except Exception as e:
            print(f"{check_mark(False)} {name} failed: {str(e)}")
            all_passed = False
    
    return all_passed

def check_gpu():
    print_header("Checking GPU Availability")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"{check_mark(True)} GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version: {torch.version.cuda}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print("   ℹ️  Training will be MUCH faster with GPU!")
        else:
            print(f"{check_mark(True)} No GPU detected - will use CPU")
            print("   ℹ️  Training will be slower but still works")
    except Exception as e:
        print(f"⚠️  Could not check GPU: {e}")

def test_imports():
    print_header("Testing Critical Imports")
    
    tests = [
        ("PyTorch", "import torch; print(f'   Version: {torch.__version__}')"),
        ("TorchVision", "import torchvision; print(f'   Version: {torchvision.__version__}')"),
        ("OpenCV", "import cv2; print(f'   Version: {cv2.__version__}')"),
        ("Flask", "import flask; print(f'   Version: {flask.__version__}')"),
    ]
    
    all_passed = True
    for name, code in tests:
        try:
            exec(code)
            print(f"{check_mark(True)} {name} imports successfully")
        except Exception as e:
            print(f"{check_mark(False)} {name} failed: {str(e)}")
            all_passed = False
    
    return all_passed

def print_summary(checks):
    print_header("Summary")
    
    total = len(checks)
    passed = sum(checks.values())
    
    print(f"\nChecks passed: {passed}/{total}\n")
    
    for check_name, status in checks.items():
        print(f"{check_mark(status)} {check_name}")
    
    if passed == total:
        print("\n" + "🎉 "*20)
        print("Everything looks good! You're ready to go!")
        print("\nNext steps:")
        print("1. If model not trained: python train_srcnn.py")
        print("2. Run the application: python app.py")
        print("3. Open browser: http://localhost:5000")
        print("🎉 "*20)
    else:
        print("\n" + "⚠️ "*20)
        print("Some issues found. Please fix them before proceeding.")
        print("\nCommon fixes:")
        print("- Missing packages: pip install -r requirements.txt")
        print("- Missing files: Check the README.md for file locations")
        print("- No dataset: Download from Kaggle and extract to dataset/")
        print("⚠️ "*20)

def main():
    print("\n" + "🔍 "*20)
    print("     Image Super-Resolution Setup Checker")
    print("🔍 "*20)
    
    checks = {
        "Python Version": check_python_version(),
        "Required Packages": check_packages(),
        "File Structure": check_file_structure(),
        "Dataset": check_dataset(),
        "Trained Model": check_model(),
        "Import Tests": test_imports()
    }
    
    check_gpu()
    print_summary(checks)

if __name__ == "__main__":
    main()
    