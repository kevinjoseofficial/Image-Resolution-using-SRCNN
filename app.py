from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import cv2
import base64
from io import BytesIO
from PIL import Image
import torch
import torch.nn as nn
import os

app = Flask(__name__)
CORS(app)

# Global variables
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE_LR = 128
IMG_SIZE_HR = 512
SCALE_FACTOR = IMG_SIZE_HR // IMG_SIZE_LR

class SRCNN(nn.Module):
    """PyTorch SRCNN Model - Same as training script"""
    def __init__(self):
        super(SRCNN, self).__init__()
        
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )
        
        self.mapping = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.upsample1 = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.upsample2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.refinement = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.reconstruction = nn.Conv2d(16, 3, kernel_size=5, padding=2)
    
    def forward(self, x):
        x = self.feature_extraction(x)
        x = self.mapping(x)
        x = self.upsample1(x)
        x = self.upsample2(x)
        x = self.refinement(x)
        x = torch.sigmoid(self.reconstruction(x))
        return x

def load_model():
    """Load trained PyTorch model"""
    global model
    try:
        model_path = 'srcnn_best.pth'
        if not os.path.exists(model_path):
            model_path = 'srcnn_final.pth'
        
        if not os.path.exists(model_path):
            print("="*70)
            print("❌ ERROR: Model file not found!")
            print("="*70)
            print("Please train the model first:")
            print("  python train_srcnn.py")
            print("="*70)
            return False
        
        model = SRCNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        print("="*70)
        print("✅ Model loaded successfully!")
        print("="*70)
        print(f"Model file:        {model_path}")
        print(f"Device:            {device}")
        print(f"Input resolution:  {IMG_SIZE_LR}x{IMG_SIZE_LR}")
        print(f"Output resolution: {IMG_SIZE_HR}x{IMG_SIZE_HR}")
        print(f"Scale factor:      {SCALE_FACTOR}x")
        print("="*70)
        return True
    except Exception as e:
        print("="*70)
        print("❌ ERROR: Failed to load model")
        print("="*70)
        print(f"Error: {e}")
        print("="*70)
        return False

def preprocess_image(image_data):
    """Convert base64 to PyTorch tensor"""
    try:
        image_bytes = base64.b64decode(image_data.split(',')[1])
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        img_array = np.array(image)
        original_size = img_array.shape[:2]
        
        lr_img = cv2.resize(img_array, (IMG_SIZE_LR, IMG_SIZE_LR))
        lr_img = lr_img.astype(np.float32) / 255.0
        
        # Convert to PyTorch tensor (HWC -> CHW)
        lr_tensor = torch.FloatTensor(lr_img).permute(2, 0, 1).unsqueeze(0)
        
        print(f"📸 Image: {original_size[1]}x{original_size[0]} → {IMG_SIZE_LR}x{IMG_SIZE_LR} → {IMG_SIZE_HR}x{IMG_SIZE_HR}")
        
        return lr_tensor, lr_img, original_size
    except Exception as e:
        raise ValueError(f"Error preprocessing: {e}")

def postprocess_image(img_array):
    """Convert numpy array to base64"""
    try:
        img_array = np.clip(img_array * 255, 0, 255).astype(np.uint8)
        image = Image.fromarray(img_array)
        buffered = BytesIO()
        image.save(buffered, format="PNG", quality=95)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    except Exception as e:
        raise ValueError(f"Error postprocessing: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/super-resolve', methods=['POST'])
def super_resolve():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded. Train model first.'}), 500
        
        data = request.get_json()
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        print(f"\n{'='*70}")
        print("🚀 Processing super-resolution...")
        print(f"{'='*70}")
        
        lr_tensor, lr_img, original_size = preprocess_image(data['image'])
        
        print(f"🔄 Upscaling {IMG_SIZE_LR}x{IMG_SIZE_LR} → {IMG_SIZE_HR}x{IMG_SIZE_HR}...")
        
        # Perform super-resolution
        with torch.no_grad():
            lr_tensor = lr_tensor.to(device)
            hr_pred = model(lr_tensor)
            hr_pred = hr_pred.cpu().squeeze(0).permute(1, 2, 0).numpy()
        
        # Create bicubic comparison
        lr_bicubic = cv2.resize(lr_img, (IMG_SIZE_HR, IMG_SIZE_HR), interpolation=cv2.INTER_CUBIC)
        
        # Convert to base64
        bicubic_image = postprocess_image(lr_bicubic)
        output_image = postprocess_image(hr_pred)
        
        print(f"✅ Super-resolution completed!")
        print(f"{'='*70}\n")
        
        return jsonify({
            'bicubic': bicubic_image,
            'output': output_image,
            'original_size': f'{original_size[1]}x{original_size[0]}',
            'lr_size': f'{IMG_SIZE_LR}x{IMG_SIZE_LR}',
            'hr_size': f'{IMG_SIZE_HR}x{IMG_SIZE_HR}',
            'message': f'Super-resolution: {IMG_SIZE_LR}x{IMG_SIZE_LR} → {IMG_SIZE_HR}x{IMG_SIZE_HR} ({SCALE_FACTOR}x)'
        })
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"{'='*70}\n")
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    if model is None:
        return jsonify({
            'loaded': False,
            'message': 'Model not loaded. Train first: python train_srcnn.py',
            'input_size': f'{IMG_SIZE_LR}x{IMG_SIZE_LR}',
            'output_size': f'{IMG_SIZE_HR}x{IMG_SIZE_HR}',
            'scale_factor': f'{SCALE_FACTOR}x'
        })
    
    return jsonify({
        'loaded': True,
        'device': str(device),
        'input_size': f'{IMG_SIZE_LR}x{IMG_SIZE_LR}',
        'output_size': f'{IMG_SIZE_HR}x{IMG_SIZE_HR}',
        'scale_factor': f'{SCALE_FACTOR}x',
        'message': f'Model ready: {IMG_SIZE_LR}x{IMG_SIZE_LR} → {IMG_SIZE_HR}x{IMG_SIZE_HR} ({SCALE_FACTOR}x)'
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'running',
        'model_loaded': model is not None,
        'device': str(device),
        'resolution': f'{IMG_SIZE_LR}x{IMG_SIZE_LR} → {IMG_SIZE_HR}x{IMG_SIZE_HR}',
        'scale_factor': f'{SCALE_FACTOR}x'
    })

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 Image Super-Resolution Server (PyTorch)")
    print("="*70)
    print(f"Configuration:")
    print(f"  Framework:         PyTorch")
    print(f"  Device:            {device}")
    print(f"  Input resolution:  {IMG_SIZE_LR}x{IMG_SIZE_LR}")
    print(f"  Output resolution: {IMG_SIZE_HR}x{IMG_SIZE_HR}")
    print(f"  Scale factor:      {SCALE_FACTOR}x")
    print("="*70)
    print("\nLoading model...")
    
    model_loaded = load_model()
    
    if model_loaded:
        print("\n" + "="*70)
        print("✅ Server ready!")
        print("="*70)
        print("\n📡 Server: http://localhost:5000")
        print("🌐 Open browser: http://localhost:5000")
        print("\nPress Ctrl+C to stop")
        print("="*70 + "\n")
    else:
        print("\n" + "="*70)
        print("⚠️  Server starting WITHOUT model")
        print("="*70)
        print("\nTo train: python train_srcnn.py")
        print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
