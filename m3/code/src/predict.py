import os
import yaml
import glob
import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import albumentations as A
import segmentation_models_pytorch as smp
from dataset import CustomImageDataset
# train.py에서 수정된 데이터 준비 함수와 유틸리티 함수를 가져옵니다.
from train import binary_miou_from_logits, set_seed

def main():
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    set_seed(config['seed'])

    # <<< 수정된 부분: 새로운 함수로 테스트 데이터 준비 >>>
    # 샘플 모드가 켜져 있으면, 테스트 데이터도 샘플링합니다.
    
    test_dir = config['source_data']['test_dir']
    print(f"Checking directory: {test_dir}")
    print(f"Full glob directory: {os.path.join(test_dir, '*.tif')}")
    test_img_paths = sorted(glob.glob(os.path.join(test_dir, '*.tif')))
    if config['sampling']['enabled']:
        num_samples = config['sampling']['num_samples']
        print(f"--- SAMPLE MODE ON: Selecting {num_samples} samples... ---")
        test_img_paths = test_img_paths[:num_samples]
    
    test_lbl_paths = [p.replace('images', 'labels') for p in test_img_paths]
    val_tf = A.Compose([A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=1.0)])
    test_dataset = CustomImageDataset(test_img_paths, test_lbl_paths, transform=val_tf)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config['training']['num_workers'])
    device = torch.device(config['device'])
    model_class = getattr(smp, config['model']['architecture'])
    model = model_class(
        encoder_name=config['model']['encoder_name'],
        encoder_weights=config['model']['encoder_weights'],
        in_channels=3, classes=1
    ).to(device)
    
    exp_dir = os.path.join(config['output']['base_dir'], config['output']['experiment_name'])

    checkpoint_path = os.path.join(exp_dir, 'best_model.pth')
    model.load_state_dict(torch.load(checkpoint_path))
    
    model.to(device)
    model.eval()
    pred_dir = os.path.join(exp_dir, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    total_miou = 0.0
    print(f"--- Starting Prediction, outputs will be saved to '{pred_dir}' ---")
    with torch.no_grad():
        for i, (imgs, labs) in enumerate(tqdm(test_loader, desc="Predicting & Evaluating")):
            imgs, labs = imgs.to(device), labs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).cpu().numpy().astype(np.uint8)
            total_miou += binary_miou_from_logits(logits, labs) * imgs.size(0)
            for j in range(preds.shape[0]):
                batch_idx = i * test_loader.batch_size + j
                if batch_idx < len(test_dataset):
                    original_filename = os.path.basename(test_dataset.image_paths[batch_idx])
                    output_path = os.path.join(pred_dir, original_filename.replace('.tif', '_pred.png'))
                    mask_to_save = preds[j].squeeze() * 255
                    cv2.imwrite(output_path, mask_to_save)
    final_miou = total_miou / len(test_dataset)
    print(f"\n--- Final Test Result ---"); print(f"Test mIoU: {final_miou:.4f}")
    log_file_path = os.path.join(exp_dir, 'training_log.csv')
    try:
        with open(log_file_path, 'a') as f: f.write(f"\ntest_miou,{final_miou:.4f}\n")
        print(f"Test metric appended to: {log_file_path}")
    except FileNotFoundError:
        print(f"Error: Log file not found at {log_file_path}. Please run train.py first.")

if __name__ == '__main__':
    main()
