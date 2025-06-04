import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import Dict, List, Any, Optional, Tuple
from transformers import AutoImageProcessor, AutoTokenizer
import requests
from pycocotools.coco import COCO
from tqdm import tqdm


class COCOCaptionDataset(Dataset):
    """
    COCO图像描述数据集
    """
    
    def __init__(self, 
                 data_dir: str,
                 annotation_file: str,
                 image_processor: AutoImageProcessor,
                 tokenizer: AutoTokenizer,
                 max_length: int = 128,
                 vision_token: str = "<vision>",
                 split: str = "train"):
        """
        初始化数据集
        
        Args:
            data_dir: 数据目录
            annotation_file: 标注文件路径
            image_processor: 图像处理器
            tokenizer: 分词器
            max_length: 最大序列长度
            vision_token: 视觉token
            split: 数据集分割（train/val/test）
        """
        self.data_dir = data_dir
        self.annotation_file = annotation_file
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.vision_token = vision_token
        self.split = split
        
        # 加载COCO标注
        self.coco = COCO(annotation_file)
        self.image_ids = list(self.coco.imgs.keys())
        
        # 为每个图像创建数据样本（每个图像可能有多个描述）
        self.samples = []
        for image_id in self.image_ids:
            ann_ids = self.coco.getAnnIds(imgIds=image_id)
            anns = self.coco.loadAnns(ann_ids)
            
            for ann in anns:
                self.samples.append({
                    'image_id': image_id,
                    'caption': ann['caption']
                })
        
        print(f"Loaded {len(self.samples)} samples from {split} split")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取数据样本
        
        Args:
            idx: 样本索引
            
        Returns:
            包含图像和文本数据的字典
        """
        sample = self.samples[idx]
        image_id = sample['image_id']
        caption = sample['caption']
        
        # 加载图像
        image_info = self.coco.imgs[image_id]
        image_path = os.path.join(self.data_dir, image_info['file_name'])
        
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # 返回一个空白图像
            image = Image.new('RGB', (224, 224), color='white')
        
        # 处理图像
        pixel_values = self.image_processor(
            image, return_tensors="pt"
        )['pixel_values'].squeeze(0)
        
        # 处理文本
        # 格式: "<vision> [caption]"
        text = f"{self.vision_token} {caption}"
        
        # 编码文本
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        
        # 创建标签（用于计算损失）
        labels = input_ids.clone()
        # 在vision token位置不计算损失
        vision_token_id = self.tokenizer.convert_tokens_to_ids(self.vision_token)
        labels[labels == vision_token_id] = -100
        # 在padding位置不计算损失
        labels[attention_mask == 0] = -100
        
        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'image_id': image_id,
            'caption': caption
        }


def download_coco_dataset(data_dir: str = "data/coco"):
    """
    下载COCO数据集
    
    Args:
        data_dir: 数据目录
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # COCO URLs
    urls = {
        'train_images': 'http://images.cocodataset.org/zips/train2017.zip',
        'val_images': 'http://images.cocodataset.org/zips/val2017.zip',
        'annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
    }
    
    for name, url in urls.items():
        filename = url.split('/')[-1]
        filepath = os.path.join(data_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"Downloading {name}...")
            response = requests.get(url, stream=True)
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as f, tqdm(
                desc=filename,
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))
            
            # 解压文件
            print(f"Extracting {filename}...")
            import zipfile
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
    
    print("COCO dataset download completed!")


def create_data_loaders(config: Dict[str, Any],
                       image_processor: AutoImageProcessor,
                       tokenizer: AutoTokenizer) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建数据加载器
    
    Args:
        config: 配置字典
        image_processor: 图像处理器
        tokenizer: 分词器
        
    Returns:
        训练、验证、测试数据加载器
    """
    data_dir = config.get("data_dir", "data/coco")
    batch_size = config.get("batch_size", 16)
    num_workers = config.get("num_workers", 4)
    max_length = config.get("max_length", 128)
    vision_token = config.get("vision_token", "<vision>")
    
    # 数据集路径
    train_images_dir = os.path.join(data_dir, "train2017")
    val_images_dir = os.path.join(data_dir, "val2017")
    train_ann_file = os.path.join(data_dir, "annotations", "captions_train2017.json")
    val_ann_file = os.path.join(data_dir, "annotations", "captions_val2017.json")
    
    # 检查数据是否存在
    if not all(os.path.exists(path) for path in [train_images_dir, val_images_dir, train_ann_file, val_ann_file]):
        print("COCO dataset not found. Please download it first.")
        print("Run: python scripts/download_coco.py")
        raise FileNotFoundError("COCO dataset not found")
    
    # 创建数据集
    train_dataset = COCOCaptionDataset(
        data_dir=train_images_dir,
        annotation_file=train_ann_file,
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_length=max_length,
        vision_token=vision_token,
        split="train"
    )
    
    val_dataset = COCOCaptionDataset(
        data_dir=val_images_dir,
        annotation_file=val_ann_file,
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_length=max_length,
        vision_token=vision_token,
        split="val"
    )
    
    # 使用验证集的一部分作为测试集
    val_size = len(val_dataset)
    test_size = min(5000, val_size // 2)
    val_dataset, test_dataset = torch.utils.data.random_split(
        val_dataset, [val_size - test_size, test_size]
    )
    
    # 导入collate_fn
    from .data_utils import collate_fn
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader
