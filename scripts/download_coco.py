#!/usr/bin/env python3
"""
下载COCO数据集脚本
"""

import os
import sys
import argparse
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def download_file(url, filepath, desc=None):
    """
    下载文件并显示进度条
    
    Args:
        url: 下载链接
        filepath: 保存路径
        desc: 描述信息
    """
    if os.path.exists(filepath):
        print(f"File {filepath} already exists, skipping download")
        return True
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f, tqdm(
            desc=desc or os.path.basename(filepath),
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        print(f"Downloaded: {filepath}")
        return True
        
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return False


def extract_zip(zip_path, extract_to):
    """
    解压ZIP文件
    
    Args:
        zip_path: ZIP文件路径
        extract_to: 解压目录
    """
    try:
        print(f"Extracting {os.path.basename(zip_path)}...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # 获取所有文件信息
            file_list = zip_ref.infolist()
            
            with tqdm(total=len(file_list), desc="Extracting") as pbar:
                for file_info in file_list:
                    zip_ref.extract(file_info, extract_to)
                    pbar.update(1)
        
        print(f"Extracted to: {extract_to}")
        return True
        
    except Exception as e:
        print(f"Error extracting {zip_path}: {e}")
        return False


def download_coco_dataset(data_dir="data/coco", keep_zip=False):
    """
    下载COCO数据集
    
    Args:
        data_dir: 数据保存目录
        keep_zip: 是否保留ZIP文件
    """
    # 创建目录
    os.makedirs(data_dir, exist_ok=True)
    
    # COCO数据集URLs
    urls = {
        'train_images': 'http://images.cocodataset.org/zips/train2017.zip',
        'val_images': 'http://images.cocodataset.org/zips/val2017.zip',
        'annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
    }
    
    print(f"Downloading COCO dataset to {data_dir}")
    print("This may take a while depending on your internet connection...")
    
    # 下载文件
    downloaded_files = []
    
    for name, url in urls.items():
        filename = url.split('/')[-1]
        filepath = os.path.join(data_dir, filename)
        
        print(f"\nDownloading {name}...")
        success = download_file(url, filepath, f"Downloading {filename}")
        
        if success:
            downloaded_files.append((name, filepath))
        else:
            print(f"Failed to download {name}")
            return False
    
    # 解压文件
    print("\nExtracting files...")
    
    for name, filepath in downloaded_files:
        success = extract_zip(filepath, data_dir)
        
        if not success:
            print(f"Failed to extract {name}")
            return False
        
        # 删除ZIP文件（如果不保留）
        if not keep_zip:
            try:
                os.remove(filepath)
                print(f"Removed ZIP file: {filepath}")
            except Exception as e:
                print(f"Warning: Failed to remove {filepath}: {e}")
    
    # 验证下载的数据
    print("\nVerifying downloaded data...")
    
    expected_dirs = ['train2017', 'val2017', 'annotations']
    missing_dirs = []
    
    for dir_name in expected_dirs:
        dir_path = os.path.join(data_dir, dir_name)
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_name)
        else:
            if dir_name in ['train2017', 'val2017']:
                # 统计图像数量
                image_count = len([f for f in os.listdir(dir_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
                print(f"  {dir_name}: {image_count} images")
            else:
                # 统计标注文件数量
                file_count = len([f for f in os.listdir(dir_path) if f.endswith('.json')])
                print(f"  {dir_name}: {file_count} annotation files")
    
    if missing_dirs:
        print(f"Error: Missing directories: {missing_dirs}")
        return False
    
    # 检查关键标注文件
    key_files = [
        'annotations/captions_train2017.json',
        'annotations/captions_val2017.json'
    ]
    
    for file_path in key_files:
        full_path = os.path.join(data_dir, file_path)
        if not os.path.exists(full_path):
            print(f"Error: Missing annotation file: {file_path}")
            return False
        else:
            file_size = os.path.getsize(full_path) / (1024 * 1024)  # MB
            print(f"  {file_path}: {file_size:.1f} MB")
    
    print(f"\nCOCO dataset download completed successfully!")
    print(f"Data saved to: {os.path.abspath(data_dir)}")
    
    # 计算总大小
    total_size = 0
    for root, dirs, files in os.walk(data_dir):
        total_size += sum(os.path.getsize(os.path.join(root, name)) for name in files)
    
    total_size_gb = total_size / (1024 * 1024 * 1024)
    print(f"Total dataset size: {total_size_gb:.1f} GB")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Download COCO dataset")
    
    parser.add_argument("--data_dir", type=str, default="data/coco", 
                       help="数据保存目录 (默认: data/coco)")
    parser.add_argument("--keep_zip", action="store_true", 
                       help="保留下载的ZIP文件")
    parser.add_argument("--force", action="store_true", 
                       help="强制重新下载（即使文件已存在）")
    
    args = parser.parse_args()
    
    # 检查磁盘空间
    if args.data_dir.startswith('/'):
        disk_path = '/'
    else:
        disk_path = '.'
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(disk_path)
        free_gb = free / (1024 * 1024 * 1024)
        
        if free_gb < 25:  # COCO数据集大约需要20GB
            print(f"Warning: Low disk space. Available: {free_gb:.1f} GB")
            print("COCO dataset requires approximately 20GB of free space")
            
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                print("Download cancelled")
                sys.exit(0)
    except Exception as e:
        print(f"Warning: Could not check disk space: {e}")
    
    # 如果强制重新下载，删除现有目录
    if args.force and os.path.exists(args.data_dir):
        print(f"Removing existing directory: {args.data_dir}")
        import shutil
        shutil.rmtree(args.data_dir)
    
    # 开始下载
    try:
        success = download_coco_dataset(args.data_dir, args.keep_zip)
        
        if success:
            print("\nDownload completed successfully!")
            print("\nYou can now run training with:")
            print("python scripts/train.py --data_dir", args.data_dir)
        else:
            print("\nDownload failed. Please check your internet connection and try again.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\nDownload interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nDownload failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
