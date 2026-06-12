#!/usr/bin/env python3
"""
压缩 SUSCAPE 数据集：缩小图片 + 降低 JPEG 质量
从 ~48GB 压缩到 ~3-4GB，适配 AutoDL 上传
"""

import os
import sys
import json
import tarfile
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============ 配置 ============
TAR_GZ = os.path.expanduser("~/Desktop/suscape_data.tar.gz")
EXTRACT_DIR = os.path.expanduser("~/Desktop/suscape_extract")
OUTPUT_TAR = os.path.expanduser("~/Desktop/suscape_compressed.tar")
MAX_SIZE = 512        # 最大边长 (像素)
JPEG_QUALITY = 60     # JPEG 质量 (1-100)
NUM_WORKERS = 8       # 并行线程数

def get_available_tool():
    """检测可用的图片处理工具"""
    for tool in ['magick', 'sips', 'convert']:
        try:
            result = subprocess.run([tool, '--version'] if tool != 'sips' else ['sips', '--help'],
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0 or tool == 'sips':
                return tool
        except FileNotFoundError:
            continue
    return None

def resize_image_magick(src, dst, max_size, quality):
    """用 ImageMagick 压缩"""
    subprocess.run([
        'magick', src,
        '-resize', f'{max_size}x{max_size}>',
        '-quality', str(quality),
        '-strip',  # 去除 EXIF 等元数据
        dst
    ], capture_output=True, timeout=30)

def resize_image_sips(src, dst, max_size, quality):
    """用 macOS 内置 sips 压缩"""
    # sips 先 resize 再转换格式
    subprocess.run(['sips', '-Z', str(max_size), '--setProperty', 'format', 'jpeg',
                    '--setCompressionQuality', str(quality), src, '--out', dst],
                   capture_output=True, timeout=30)

def process_image(src_path, dst_path, tool):
    """处理单张图片"""
    try:
        resize_fn = resize_image_sips if tool == 'sips' else resize_image_magick
        resize_fn(str(src_path), str(dst_path), MAX_SIZE, JPEG_QUALITY)
        orig_size = src_path.stat().st_size
        new_size = dst_path.stat().st_size
        return True, orig_size, new_size
    except Exception as e:
        return False, 0, 0

def main():
    print("=" * 60)
    print("  SUSCAPE 数据集压缩工具")
    print("  目标: 缩小到 512px, JPEG quality=60")
    print("=" * 60)

    # Step 1: 检测工具
    tool = get_available_tool()
    print(f"\n使用工具: {tool or '未找到！'}")
    if not tool:
        print("ERROR: 未找到图片处理工具")
        print("请安装: brew install imagemagick")
        sys.exit(1)

    # Step 2: 解压 (如果还没解压)
    if not os.path.isdir(EXTRACT_DIR):
        print(f"\n[1/4] 解压 {TAR_GZ} ...")
        print("      (这需要几分钟，48GB 数据)")
        os.makedirs(EXTRACT_DIR, exist_ok=True)
        with tarfile.open(TAR_GZ, 'r:gz') as tar:
            # 找到实际的根目录名
            members = tar.getmembers()
            root = members[0].name  # 通常是 "未命名文件夹"
            tar.extractall(EXTRACT_DIR)
        print(f"      解压完成")
    else:
        print(f"\n[1/4] 已解压，跳过: {EXTRACT_DIR}")

    # 找到实际的数据目录
    entries = os.listdir(EXTRACT_DIR)
    actual_root = os.path.join(EXTRACT_DIR, entries[0])
    scenes_dir = os.path.join(actual_root, 'suscape_scenes')
    qa_dir = os.path.join(actual_root, 'suscape_qa_sharegpt')
    
    if not os.path.isdir(scenes_dir):
        print(f"ERROR: 找不到 scenes 目录: {scenes_dir}")
        sys.exit(1)

    # Step 3: 压缩图片
    output_scenes = os.path.join(EXTRACT_DIR, 'compressed', 'suscape_scenes')
    os.makedirs(output_scenes, exist_ok=True)

    # 收集所有图片
    all_images = []
    for scene in sorted(os.listdir(scenes_dir)):
        scene_dir = os.path.join(scenes_dir, scene, 'camera')
        if not os.path.isdir(scene_dir):
            continue
        for view in os.listdir(scene_dir):
            view_dir = os.path.join(scene_dir, view)
            if not os.path.isdir(view_dir):
                continue
            for img_file in os.listdir(view_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    src = os.path.join(view_dir, img_file)
                    dst_dir = os.path.join(output_scenes, scene, 'camera', view)
                    os.makedirs(dst_dir, exist_ok=True)
                    dst = os.path.join(dst_dir, img_file)
                    if not dst.lower().endswith('.jpg'):
                        dst = os.path.splitext(dst)[0] + '.jpg'
                    all_images.append((src, dst))

    print(f"\n[2/4] 压缩图片: {len(all_images)} 张")
    print(f"      工具: {tool}, 最大边: {MAX_SIZE}px, 质量: {JPEG_QUALITY}")

    total_orig = 0
    total_new = 0
    done = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(process_image, s, d, tool): (s, d) for s, d in all_images}
        for future in as_completed(futures):
            success, orig, new = future.result()
            if success:
                total_orig += orig
                total_new += new
            else:
                errors += 1
            done += 1
            if done % 5000 == 0:
                ratio = total_new / total_orig * 100 if total_orig else 0
                print(f"      进度: {done}/{len(all_images)} "
                      f"({done/len(all_images)*100:.0f}%) "
                      f"压缩率: {ratio:.1f}%")

    ratio = total_new / total_orig * 100 if total_orig else 0
    print(f"      完成! {len(all_images) - errors}/{len(all_images)} 成功")
    print(f"      原始: {total_orig/1024/1024/1024:.1f} GB")
    print(f"      压缩: {total_new/1024/1024/1024:.1f} GB")
    print(f"      压缩率: {ratio:.1f}%")

    # Step 4: 打包
    print(f"\n[3/4] 打包压缩后的数据...")
    compressed_qa = os.path.join(actual_root, 'suscape_qa_sharegpt')

    with tarfile.open(OUTPUT_TAR, 'w') as tar:
        # 打包压缩后的图片
        print("      添加图片...")
        for scene in sorted(os.listdir(output_scenes)):
            tar.add(os.path.join(output_scenes, scene),
                   arcname=f'suscape_scenes/{scene}')
        # 打包 QA JSON (不需要压缩)
        print("      添加 QA 数据...")
        tar.add(compressed_qa, arcname='suscape_qa_sharegpt')

    output_size = os.path.getsize(OUTPUT_TAR)
    print(f"      输出: {OUTPUT_TAR}")
    print(f"      大小: {output_size/1024/1024/1024:.2f} GB")

    print(f"\n[4/4] 清理临时文件...")
    import shutil
    shutil.rmtree(output_scenes, ignore_errors=True)
    
    print(f"\n{'='*60}")
    print(f"  完成！上传命令:")
    print(f"  scp {OUTPUT_TAR} root@<AutoDL-IP>:/root/autodl-tmp/")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
