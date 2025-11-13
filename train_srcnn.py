import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import time

# GPU Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("\n" + "="*70)
print("PyTorch GPU Configuration")
print("="*70)
if torch.cuda.is_available():
    print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"   Training will use GPU (MUCH FASTER!)")
else:
    print("ℹ️  No GPU - using CPU")
print("="*70 + "\n")

# Configuration - SAME AS YOUR CODE
IMG_SIZE_LR = 128
IMG_SIZE_HR = 512
BATCH_SIZE = 2
EPOCHS = 200
LEARNING_RATE = 0.00005
SCALE_FACTOR = IMG_SIZE_HR // IMG_SIZE_LR

# Dataset paths (Windows compatible)
LR_PATH = 'dataset/low_res'
HR_PATH = 'dataset/high_res'

class SRDataset(Dataset):
    """PyTorch Dataset for Super-Resolution"""
    def __init__(self, lr_images, hr_images):
        # Convert NHWC to NCHW for PyTorch
        self.lr_images = torch.FloatTensor(lr_images).permute(0, 3, 1, 2)
        self.hr_images = torch.FloatTensor(hr_images).permute(0, 3, 1, 2)
    
    def __len__(self):
        return len(self.lr_images)
    
    def __getitem__(self, idx):
        return self.lr_images[idx], self.hr_images[idx]

def load_dataset(lr_path, hr_path, max_images=None):
    """Load and preprocess - EXACT SAME AS YOUR CODE"""
    lr_images = []
    hr_images = []
    
    lr_files = sorted([f for f in os.listdir(lr_path) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
    hr_files = sorted([f for f in os.listdir(hr_path) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))])
    
    print(f"Found {len(lr_files)} LR images and {len(hr_files)} HR images")
    
    if max_images:
        lr_files = lr_files[:max_images]
        hr_files = hr_files[:max_images]
    
    used_lr_files = set()
    used_hr_files = set()
    paired_count = 0
    unpaired_lr = 0
    
    for lr_filename in lr_files:
        lr_img = cv2.imread(os.path.join(lr_path, lr_filename))
        if lr_img is None:
            continue
        lr_img = cv2.cvtColor(lr_img, cv2.COLOR_BGR2RGB)
        lr_img = cv2.resize(lr_img, (IMG_SIZE_LR, IMG_SIZE_LR))
        
        hr_filename = lr_filename
        hr_img_path = os.path.join(hr_path, hr_filename)
        
        if not os.path.exists(hr_img_path):
            base_name = os.path.splitext(lr_filename)[0]
            for ext in ['.jpg', '.png', '.jpeg', '.bmp', '.JPG', '.PNG']:
                hr_img_path = os.path.join(hr_path, base_name + ext)
                if os.path.exists(hr_img_path):
                    hr_filename = base_name + ext
                    break
        
        if os.path.exists(hr_img_path):
            hr_img = cv2.imread(hr_img_path)
            if hr_img is not None:
                hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)
                hr_img = cv2.resize(hr_img, (IMG_SIZE_HR, IMG_SIZE_HR))
                lr_images.append(lr_img)
                hr_images.append(hr_img)
                used_lr_files.add(lr_filename)
                used_hr_files.add(hr_filename)
                paired_count += 1
        else:
            hr_synthetic = cv2.resize(lr_img, (IMG_SIZE_HR, IMG_SIZE_HR), interpolation=cv2.INTER_CUBIC)
            lr_images.append(lr_img)
            hr_images.append(hr_synthetic)
            used_lr_files.add(lr_filename)
            unpaired_lr += 1
    
    unpaired_hr = 0
    for hr_filename in hr_files:
        if hr_filename in used_hr_files:
            continue
        
        base_name = os.path.splitext(hr_filename)[0]
        already_used = False
        for used_hr in used_hr_files:
            if os.path.splitext(used_hr)[0] == base_name:
                already_used = True
                break
        
        if already_used:
            continue
            
        hr_img = cv2.imread(os.path.join(hr_path, hr_filename))
        if hr_img is not None:
            hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)
            hr_img = cv2.resize(hr_img, (IMG_SIZE_HR, IMG_SIZE_HR))
            lr_synthetic = cv2.resize(hr_img, (IMG_SIZE_LR, IMG_SIZE_LR), interpolation=cv2.INTER_CUBIC)
            lr_images.append(lr_synthetic)
            hr_images.append(hr_img)
            used_hr_files.add(hr_filename)
            unpaired_hr += 1
    
    lr_images = np.array(lr_images, dtype=np.float32) / 255.0
    hr_images = np.array(hr_images, dtype=np.float32) / 255.0
    
    print(f"\nDataset Summary:")
    print(f"  Paired images: {paired_count}")
    print(f"  LR-only (synthetic HR): {unpaired_lr}")
    print(f"  HR-only (synthetic LR): {unpaired_hr}")
    print(f"  Total training pairs: {len(lr_images)}")
    
    return lr_images, hr_images

class SRCNN(nn.Module):
    """PyTorch SRCNN - SAME ARCHITECTURE AS YOUR CODE"""
    def __init__(self):
        super(SRCNN, self).__init__()
        
        # Feature extraction
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )
        
        # Non-linear mapping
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
        
        # First upsampling (2x: 128→256)
        self.upsample1 = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Second upsampling (2x: 256→512)
        self.upsample2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Refinement
        self.refinement = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Reconstruction
        self.reconstruction = nn.Conv2d(16, 3, kernel_size=5, padding=2)
    
    def forward(self, x):
        x = self.feature_extraction(x)
        x = self.mapping(x)
        x = self.upsample1(x)
        x = self.upsample2(x)
        x = self.refinement(x)
        x = torch.sigmoid(self.reconstruction(x))
        return x

def calculate_metrics(hr_true, hr_pred):
    """Calculate PSNR and SSIM - SAME AS YOUR CODE"""
    psnr_values = []
    ssim_values = []
    
    for i in range(len(hr_true)):
        true_img = (hr_true[i] * 255).astype(np.uint8)
        pred_img = (hr_pred[i] * 255).astype(np.uint8)
        psnr = peak_signal_noise_ratio(true_img, pred_img, data_range=255)
        ssim = structural_similarity(true_img, pred_img, multichannel=True, 
                                     channel_axis=2, data_range=255)
        psnr_values.append(psnr)
        ssim_values.append(ssim)
    
    return np.mean(psnr_values), np.mean(ssim_values)

def plot_results(history, model, test_loader):
    """Plot training history - SAME STYLE AS YOUR CODE"""
    plt.figure(figsize=(20, 10))
    
    plt.subplot(2, 4, 1)
    plt.plot(history['train_loss'], label='Training Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.legend(fontsize=10)
    plt.title('Training History', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    model.eval()
    with torch.no_grad():
        samples_shown = 0
        for lr, hr in test_loader:
            if samples_shown >= 3:
                break
            
            lr = lr.to(device)
            hr = hr.cpu().numpy().transpose(0, 2, 3, 1)
            pred = model(lr).cpu().numpy().transpose(0, 2, 3, 1)
            lr_np = lr.cpu().numpy().transpose(0, 2, 3, 1)
            
            for i in range(len(lr)):
                if samples_shown >= 3:
                    break
                
                lr_bicubic = cv2.resize(lr_np[i], (IMG_SIZE_HR, IMG_SIZE_HR), interpolation=cv2.INTER_CUBIC)
                
                plt.subplot(2, 4, samples_shown*2 + 2)
                plt.imshow(lr_bicubic)
                plt.title(f'Sample {samples_shown+1}: Bicubic Upscale', fontsize=11)
                plt.axis('off')
                
                plt.subplot(2, 4, samples_shown*2 + 3)
                plt.imshow(np.clip(pred[i], 0, 1))
                
                psnr_sample = peak_signal_noise_ratio((hr[i] * 255).astype(np.uint8), 
                                                      (pred[i] * 255).astype(np.uint8), 
                                                      data_range=255)
                ssim_sample = structural_similarity((hr[i] * 255).astype(np.uint8),
                                                   (pred[i] * 255).astype(np.uint8),
                                                   multichannel=True, channel_axis=2, data_range=255)
                
                plt.title(f'Super-Resolved\nPSNR: {psnr_sample:.2f}dB | SSIM: {ssim_sample:.3f}', fontsize=11)
                plt.axis('off')
                samples_shown += 1
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=200, bbox_inches='tight')
    print("Results saved to training_results.png")

def main():
    print("\n" + "="*70)
    print("Image Super-Resolution Training - 4x Upscaling (128→512)")
    print("="*70 + "\n")
    
    print(f"Configuration:")
    print(f"  Input size:  {IMG_SIZE_LR}x{IMG_SIZE_LR}")
    print(f"  Output size: {IMG_SIZE_HR}x{IMG_SIZE_HR}")
    print(f"  Scale factor: {SCALE_FACTOR}x")
    print(f"  Batch size:  {BATCH_SIZE}")
    print(f"  Epochs:      {EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Device: {device}")
    print()
    
    print("Loading dataset...")
    lr_images, hr_images = load_dataset(LR_PATH, HR_PATH)
    
    if len(lr_images) == 0:
        print("ERROR: No images loaded!")
        return
    
    X_train, X_test, y_train, y_test = train_test_split(
        lr_images, hr_images, test_size=0.2, random_state=42
    )
    
    print(f"\nDataset Split:")
    print(f"  Training set:   {len(X_train)} images")
    print(f"  Validation set: {len(X_test)} images")
    
    train_dataset = SRDataset(X_train, y_train)
    test_dataset = SRDataset(X_test, y_test)
    
    # FIXED: num_workers=0 for Windows compatibility
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    
    print("\nBuilding SRCNN model...")
    model = SRCNN().to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # FIXED: Removed verbose=True for compatibility
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    
    print("\n" + "="*70)
    print("Starting Training")
    print("="*70)
    if torch.cuda.is_available():
        print(f"Training with GPU: ~9-10 hours for 1500+ images")
    else:
        print(f"Training with CPU: ~1-2 days")
    print("="*70 + "\n")
    
    start_time = time.time()
    
    try:
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0.0
            
            for lr_batch, hr_batch in train_loader:
                lr_batch, hr_batch = lr_batch.to(device), hr_batch.to(device)
                
                optimizer.zero_grad()
                outputs = model(lr_batch)
                loss = criterion(outputs, hr_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for lr_batch, hr_batch in test_loader:
                    lr_batch, hr_batch = lr_batch.to(device), hr_batch.to(device)
                    outputs = model(lr_batch)
                    loss = criterion(outputs, hr_batch)
                    val_loss += loss.item()
            
            val_loss /= len(test_loader)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), 'srcnn_best.pth')
                print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f} ✓ (Best)")
            else:
                print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
            
            scheduler.step(val_loss)
            
    except KeyboardInterrupt:
        print("\n\nTraining interrupted! Loading best model...")
        model.load_state_dict(torch.load('srcnn_best.pth'))
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time/60:.1f} minutes")
    
    print("\nEvaluating model...")
    model.eval()
    y_pred = []
    y_true = []
    
    with torch.no_grad():
        for lr_batch, hr_batch in test_loader:
            lr_batch = lr_batch.to(device)
            outputs = model(lr_batch).cpu().numpy().transpose(0, 2, 3, 1)
            hr_batch = hr_batch.numpy().transpose(0, 2, 3, 1)
            y_pred.extend(outputs)
            y_true.extend(hr_batch)
    
    psnr, ssim = calculate_metrics(np.array(y_true), np.array(y_pred))
    
    y_bicubic = []
    for lr_batch, _ in test_loader:
        lr_np = lr_batch.numpy().transpose(0, 2, 3, 1)
        for img in lr_np:
            bicubic = cv2.resize(img, (IMG_SIZE_HR, IMG_SIZE_HR), interpolation=cv2.INTER_CUBIC)
            y_bicubic.append(bicubic)
    
    psnr_bicubic, ssim_bicubic = calculate_metrics(np.array(y_true), np.array(y_bicubic))
    
    print(f"\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"\nBaseline (Bicubic Interpolation):")
    print(f"  PSNR: {psnr_bicubic:.2f} dB")
    print(f"  SSIM: {ssim_bicubic:.4f}")
    print(f"\nSuper-Resolution Model:")
    print(f"  PSNR: {psnr:.2f} dB  (Δ {psnr - psnr_bicubic:+.2f} dB)")
    print(f"  SSIM: {ssim:.4f}  (Δ {ssim - ssim_bicubic:+.4f})")
    print("="*70 + "\n")
    
    torch.save(model.state_dict(), 'srcnn_final.pth')
    print("✓ Model saved as 'srcnn_final.pth'")
    print("✓ Best model saved as 'srcnn_best.pth'")
    
    print("\nGenerating visualization...")
    plot_results(history, model, test_loader)
    
    print("\n✅ Training complete! Run: python app.py")

if __name__ == "__main__":
    main()
