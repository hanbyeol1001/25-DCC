import os
import yaml
import glob
import torch
import cv2
import numpy as np
import argparse
import logging 
from torch.utils.data import DataLoader
from tqdm import tqdm
import albumentations as A
import segmentation_models_pytorch as smp
from dataset import CustomImageDataset, prepare_data
# train.py에서 수정된 데이터 준비 함수와 유틸리티 함수를 가져옵니다.
from train import binary_miou_from_logits, set_seed

def main():
    # 1. 커맨드 라인 인자 설정
    parser = argparse.ArgumentParser(description=
                                     "Test a segmentation model with command-line arguments.")
    parser.add_argument('--experiment_name', type=str, required=True, 
                        help='Name of the experiment to test (required)')
    args = parser.parse_args()
    
    # 2. 훈련 시 저장된 config 파일 불러오기
    exp_dir = os.path.join('../../output', args.experiment_name)
    config_path = os.path.join(exp_dir, 'config.yaml')
    
    # config 파일이 없으면 오류 메시지를 출력하고 종료
    if not os.path.exists(config_path):
        print(f"오류: '{config_path}' 파일을 찾을 수 없습니다. 스크립트를 중단합니다.")
        return
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)    
        
    set_seed(config['seed'])
    
    # 3. 로거 설정
    log_file_path = os.path.join(exp_dir, 'testing_log.log')
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file_path),
            logging.StreamHandler()
        ]
    )

    logging.info("--- Starting Test ---")
    logging.info(f"테스트할 실험 폴더: {exp_dir}")
    
    # 4. 데이터셋 및 데이터로더 준비        
    test_img_paths, test_lbl_paths = prepare_data(config, 'test')
    logging.info(f"Total training data paths prepared: {len(test_img_paths)}")
    
    val_tf = A.Compose([A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), 
                                    max_pixel_value=1.0)])
    test_dataset = CustomImageDataset(test_img_paths, test_lbl_paths, transform=val_tf)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], 
                             shuffle=False, num_workers=config['training']['num_workers'])
    
    # 5. 모델 로드 및 설정
    device = torch.device(config['device'])
    model_class = getattr(smp, config['model']['architecture'])
    model = model_class(
        encoder_name=config['model']['encoder_name'],
        encoder_weights=config['model']['encoder_weights'],
        in_channels=3, classes=1
    ).to(device)
    
    checkpoint_path = os.path.join(exp_dir, 'best_model.pth')
    if not os.path.exists(checkpoint_path):
        logging.error(
            f"Error: Best model checkpoint not found at '{checkpoint_path}'. Aborting."
        )
        return # 모델 파일이 없으면 종료
    
    model.load_state_dict(torch.load(checkpoint_path))
    
    model.to(device)
    model.eval()
    
    # 6. 예측 및 결과 저장
    pred_dir = os.path.join(exp_dir, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    total_miou = 0.0
    
    logging.info(f"--- Starting Prediction, outputs will be saved to '{pred_dir}' ---")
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
                    
    # 7. 최종 결과 출력 및 CSV에 기록                    
    final_miou = total_miou / len(test_dataset)
    logging.info(f"\n--- Final Test Result ---")
    print(f"Test mIoU: {final_miou:.4f}")
    
    log_file_path = os.path.join(exp_dir, 'training_log.csv')
    try:
        with open(log_file_path, 'a') as f: f.write(f"\ntest_miou,{final_miou:.4f}\n")
        logging.info(f"Test metric appended to: {log_file_path}")
    except FileNotFoundError:
        logging.info(f"Error: Log file not found at {log_file_path}. Please run train.py first.")

if __name__ == '__main__':
    main()
