import os
import torch
import rasterio
import numpy as np
from torch.utils.data import Dataset
import logging
import random

class CustomImageDataset(Dataset):
    """
    이미지 및 라벨 파일 경로 리스트를 직접 받아 처리하는 데이터셋 클래스.
    """
    def __init__(self, image_paths, label_paths, transform=None):
        assert len(image_paths) == len(label_paths), "이미지·라벨 파일 개수 불일치"
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform = transform

    def _scale_to_float(self, arr):
        """
        데이터 타입에 관계없이 항상 이미지별 Min-Max 스케일링을 수행하여
        명암비를 보존하고 0~1 범위의 float 타입으로 변환합니다.
        """
        arr = arr.astype(np.float32)
        min_val = arr.min()
        max_val = arr.max()
        
        if max_val - min_val > 1e-6:
            arr = (arr - min_val) / (max_val - min_val)
        else:
            arr.fill(0)
            
        return arr

    def __getitem__(self, idx):
        img_p = self.image_paths[idx]
        lab_p = self.label_paths[idx]

        with rasterio.open(img_p) as src:
            img = src.read([1,2,3])
            img = self._scale_to_float(img)

        with rasterio.open(lab_p) as src:
            lab = src.read(1)
            # 실제 객체 픽셀 값인 90을 기준으로 1(객체)과 0(배경)으로 변환합니다.
            lab = (lab == 90).astype(np.float32)

        # ToTensor
        img = torch.from_numpy(img)
        lab = torch.from_numpy(lab).unsqueeze(0)

        if self.transform is not None:
            img_hwc = img.permute(1,2,0).numpy()
            lab_hw  = lab.squeeze(0).numpy()
            aug = self.transform(image=img_hwc, mask=lab_hw)
            img = torch.from_numpy(aug["image"].transpose(2,0,1)).float()
            lab = torch.from_numpy(aug["mask"]).unsqueeze(0).float()

        return img, lab

    def __len__(self):
        return len(self.image_paths)


def prepare_data(config, data_type='train'):
    source_dir = config['source_data'][f'{data_type}_dir']
    source_img_dir = source_dir
    source_lbl_dir = os.path.join(source_dir, 'labels')
    logger = logging.getLogger(__name__)
    

    # 1. 원격 드라이브의 이미지와 라벨 폴더를 스캔
    # `.tif` 파일만 필터링합니다.
    all_img_files = sorted([f for f in os.listdir(source_img_dir) if f.endswith('.tif')])
    all_lbl_files_set = set(os.listdir(source_lbl_dir))

    # 2. 샘플링 모드 적용
    if config['sampling']['enabled']:
        logger.info(f"--- SAMPLE MODE ON: Selecting {config['sampling']['num_samples']} samples for {data_type}... ---")
        random.shuffle(all_img_files)
        files_to_use = all_img_files[:config['sampling']['num_samples']]
    else:
        logger.info(f"--- FULL DATA MODE: Using all {len(all_img_files)} files for {data_type}... ---")
        files_to_use = all_img_files

    # 3. 이미지와 라벨 파일의 전체 경로를 생성합니다.
    img_paths = [os.path.join(source_img_dir, f) for f in files_to_use]
    lbl_paths = [os.path.join(source_lbl_dir, f) for f in files_to_use]
    
    # 라벨 파일이 존재하지 않는 경우 필터링
    # set 조회를 통해 빠른 검증이 가능합니다.
    valid_paths = []
    for img_p, lbl_p in zip(img_paths, lbl_paths):
        if os.path.basename(lbl_p) in all_lbl_files_set:
            valid_paths.append((img_p, lbl_p))

    valid_img_paths = [p[0] for p in valid_paths]
    valid_lbl_paths = [p[1] for p in valid_paths]

    return valid_img_paths, valid_lbl_paths
