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
from dataset import CustomImageDataset, prepare_data
import rasterio
from datetime import datetime
import logging
import warnings
warnings.filterwarnings("ignore")
import argparse 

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


def train_and_validate(config, model, train_loader, val_loader, criterion, optimizer, device, csv_log_path):
    best_val_miou = -1.0; scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    epochs = config['training']['epochs']
    
    exp_dir = os.path.join(config['output']['base_dir'], config['output']['experiment_name'])
    os.makedirs(exp_dir, exist_ok=True)
    checkpoint_path = os.path.join(exp_dir, 'best_model.pth')
    val_period = config['validation']['val_period']
    
    with open(csv_log_path, 'w') as f: f.write("epoch,train_loss,train_miou,val_miou\n")
        
    logging.info(f"All outputs for this run will be saved in: {exp_dir}")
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
            logging.info(f"\nEp{ep:02d} | Train Loss {tr_loss:.4f} mIoU {tr_miou:.4f} | Val mIoU {va_miou:.4f}")
            logging.info("") 
        else:
            # 검증을 건너뛸 경우
            logging.info(f"\nEp{ep:02d} | Train Loss {tr_loss:.4f} mIoU {tr_miou:.4f}")
            logging.info("") 
            current_val_miou = -1.0 # 검증을 건너뛰었음을 나타내기 위해 -1.0으로 설정

        with open(csv_log_path, 'a') as f: f.write(f"{ep},{tr_loss:.4f},{tr_miou:.4f},{va_miou:.4f}\n")
        if ep % val_period == 0 and current_val_miou > best_val_miou:
            best_val_miou = current_val_miou; torch.save(model.state_dict(), checkpoint_path)
            logging.info(f"✓ Best mIoU updated: {best_val_miou:.4f} (model saved to {checkpoint_path})")
            logging.info("") 
            

# --- main 함수 (데이터 복사 로직 변경) ---
def main():
    parser = argparse.ArgumentParser(description="Train a segmentation model with command-line arguments.")
    parser.add_argument('--model', type=str, default=None, help='Model architecture (e.g., Unet)')
    parser.add_argument('--encoder', type=str, default=None, help='Encoder model name (e.g., resnet34)')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size for training and validation')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate for the optimizer')
    parser.add_argument('--epochs', type=int, default=None, help='Number of training epochs')
    args = parser.parse_args()

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    # 명령줄 인자로 config 덮어쓰기
    if args.encoder:
        config['model']['encoder_name'] = args.encoder
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.epochs:
        config['training']['epochs'] = args.epochs
    
    # 동적으로 experiment_name 생성
    # 인자가 제공되지 않은 경우, config 파일의 기본값을 사용
    model_name = args.model if args.model else config['model']['architecture']
    encoder_name = args.encoder if args.encoder else config['model']['encoder_name']
    epochs = args.epochs if args.epochs else config['training']['epochs']
    
    # 현재 시각을 'YYYYMMDD_HHMMSS' 형식으로 포맷팅합니다.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config['output']['experiment_name'] = f"{model_name}_{encoder_name}_epoch{epochs}_{timestamp}"     
    
    set_seed(config['seed'])
    g = torch.Generator(); g.manual_seed(config['seed'])
    
    exp_dir = os.path.join(config['output']['base_dir'], config['output']['experiment_name'])
    os.makedirs(exp_dir, exist_ok=True)

    log_file_path = os.path.join(exp_dir, 'training_log.log')
    csv_log_path = os.path.join(exp_dir, 'training_log.csv')
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file_path),
            logging.StreamHandler()
        ]
    )
    
    # --- 추가된 부분: 최종 config 저장 ---
    final_config_path = os.path.join(exp_dir, f"config.yaml")
    with open(final_config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    logging.info(f"Final config saved to: {final_config_path}")
    # ------------------------------------
    
    logging.info("--- Splitting Train/Validation Data ---")
    all_train_img_paths, all_train_lbl_paths = prepare_data(config, 'train')
    logging.info(f"Total training data paths prepared: {len(all_train_img_paths)}")
    
    # 여기서는 다시 섞지 않아도 됨 (이미 샘플링 시 섞었기 때문)
    split_idx = int(len(all_train_img_paths) * (1 - config['data_split']['val_ratio']))
    train_img_paths, val_img_paths = all_train_img_paths[:split_idx], all_train_img_paths[split_idx:]
    train_lbl_paths, val_lbl_paths = all_train_lbl_paths[:split_idx], all_train_lbl_paths[split_idx:]

    logging.info(f"Data prepared: {len(train_img_paths)} train samples, {len(val_img_paths)} validation samples.")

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
    logging.info("--- Starting Training ---")
    train_and_validate(config, model, train_loader, val_loader, criterion, optimizer, device, csv_log_path)
    logging.info("--- Training Finished ---")


if __name__ == '__main__':
    main()
