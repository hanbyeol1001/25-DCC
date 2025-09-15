import os
import random
import shutil
import yaml
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from dataset import CustomImageDataset
import rasterio
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

# --- 유틸리티 함수들 ---
def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    

def binary_miou_from_logits(logits, labels, thr=0.5, eps=1e-6):
    probs = torch.sigmoid(logits); preds = (probs > thr).float(); labels = (labels > 0.5).float()
    inter = (preds * labels).sum(); union = preds.sum() + labels.sum() - inter
    iou_fg = (inter + eps) / (union + eps)
    preds_bg, labels_bg = 1.0 - preds, 1.0 - labels; inter_bg = (preds_bg * labels_bg).sum()
    union_bg = preds_bg.sum() + labels_bg.sum() - inter_bg; iou_bg = (inter_bg + eps) / (union_bg + eps)
    return ((iou_fg + iou_bg) / 2).item()


def train_and_validate(config, model, train_loader, val_loader, criterion, optimizer, device):
    best_val_miou = -1.0; scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    epochs = config['training']['epochs']
    exp_dir = os.path.join(config['output']['base_dir'], config['output']['experiment_name'])
    os.makedirs(exp_dir, exist_ok=True)
    log_file_path = os.path.join(exp_dir, 'training_log.csv'); checkpoint_path = os.path.join(exp_dir, 'best_model.pth')
    val_period = config['validation']['val_period']
    with open(log_file_path, 'w') as f: f.write("epoch,train_loss,train_miou,val_miou\n")
    print(f"All outputs for this run will be saved in: {exp_dir}")
    for ep in range(1, epochs + 1):
        va_miou = -1.0 

        # 훈련 단계 시작
        model.train(); tr_loss = tr_miou = 0.0
        for imgs, labs in tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [TRAIN]"):
            imgs, labs = imgs.to(device), labs.to(device); optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.type=="cuda")): logits = model(imgs); loss = criterion(logits, labs)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            tr_loss += loss.item() * imgs.size(0); tr_miou += binary_miou_from_logits(logits.detach(), labs) * imgs.size(0)
        tr_loss /= len(train_loader.dataset); tr_miou /= len(train_loader.dataset)
        current_val_miou = 0.0
        if ep % val_period == 0:
            model.eval()
            va_miou = 0.0
            with torch.no_grad():
                for imgs, labs in tqdm(val_loader, desc=f"Epoch {ep}/{epochs} [VALID]"):
                    imgs, labs = imgs.to(device), labs.to(device)
                    with torch.cuda.amp.autocast(enabled=(device.type=="cuda")): logits = model(imgs)
                    va_miou += binary_miou_from_logits(logits, labs) * imgs.size(0)
            va_miou /= len(val_loader.dataset)
            current_val_miou = va_miou
            print(f"\nEp{ep:02d} | Train Loss {tr_loss:.4f} mIoU {tr_miou:.4f} | Val mIoU {va_miou:.4f}")
        else:
            # 검증을 건너뛸 경우
            print(f"\nEp{ep:02d} | Train Loss {tr_loss:.4f} mIoU {tr_miou:.4f}")
            current_val_miou = -1.0 # 검증을 건너뛰었음을 나타내기 위해 -1.0으로 설정

        with open(log_file_path, 'a') as f: f.write(f"{ep},{tr_loss:.4f},{tr_miou:.4f},{va_miou:.4f}\n")
        if ep % val_period == 0 and current_val_miou > best_val_miou:
            best_val_miou = current_val_miou; torch.save(model.state_dict(), checkpoint_path)
            print(f"✓ Best mIoU updated: {best_val_miou:.4f} (model saved to {checkpoint_path})")

# --- main 함수 (데이터 복사 로직 변경) ---
def main():
    with open('config.yaml', 'r') as f: config = yaml.safe_load(f)
    set_seed(config['seed'])
    g = torch.Generator(); g.manual_seed(config['seed'])
    
    print("--- Splitting Train/Validation Data ---")
    train_dir = config['source_data']['train_dir']
    print(f"Checking directory: {train_dir}")
    print(f"Full glob pattern: {os.path.join(train_dir, '*.tif')}")

    # 수정된 부분: glob을 사용하여 .tif 파일만 찾기
    all_train_img_paths = sorted(glob.glob(os.path.join(train_dir, '*.tif')))
    
    if config['sampling']['enabled']:
        num_samples = config['sampling']['num_samples']
        print(f"--- SAMPLE MODE ON: Selecting {num_samples} samples... ---")
        random.shuffle(all_train_img_paths)
        all_train_img_paths = all_train_img_paths[:num_samples]
    # 여기서는 다시 섞지 않아도 됨 (이미 샘플링 시 섞었기 때문)
    split_idx = int(len(all_train_img_paths) * (1 - config['data_split']['val_ratio']))
    train_img_paths, val_img_paths = all_train_img_paths[:split_idx], all_train_img_paths[split_idx:]
    train_lbl_paths = [p.replace('images', 'labels') for p in train_img_paths]
    val_lbl_paths = [p.replace('images', 'labels') for p in val_img_paths]
    print(f"Train samples: {len(train_img_paths)}, Validation samples: {len(val_img_paths)}")

    # ... (나머지 main 함수 코드는 이전과 동일하게 유지) ...
    imagenet_mean, imagenet_std  = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_tf = A.Compose([A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.3), A.Normalize(mean=imagenet_mean, std=imagenet_std, max_pixel_value=1.0)])
    val_tf = A.Compose([A.Normalize(mean=imagenet_mean, std=imagenet_std, max_pixel_value=1.0)])
    train_dataset = CustomImageDataset(train_img_paths, train_lbl_paths, transform=train_tf)
    val_dataset = CustomImageDataset(val_img_paths, val_lbl_paths, transform=val_tf)
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True, num_workers=config['training']['num_workers'], worker_init_fn=seed_worker, generator=g, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config['training']['num_workers'], worker_init_fn=seed_worker, generator=g, pin_memory=True)
    device = torch.device(config['device'])
    model_class = getattr(smp, config['model']['architecture'])
    model = model_class(
        encoder_name=config['model']['encoder_name'],
        encoder_weights=config['model']['encoder_weights'],
        in_channels=3, classes=1
    ).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    print("--- Starting Training ---")
    train_and_validate(config, model, train_loader, val_loader, criterion, optimizer, device)
    print("--- Training Finished ---")


if __name__ == '__main__':
    main()
