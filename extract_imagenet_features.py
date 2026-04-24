import torch
import clip
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import os
from tqdm import tqdm
import argparse

class ImageNetClassDataset(Dataset):
    """加载单个 ImageNet 类别的所有图片"""
    def __init__(self, image_dir, class_id, transform):
        self.image_dir = os.path.join(image_dir, class_id)
        self.transform = transform
        self.image_files = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith(('.jpeg', '.jpg', '.png'))
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        return self.transform(image)


def extract_features_for_class(clip_model, dataloader, device):
    """提取单个类别的所有图片特征"""
    all_features = []
    with torch.no_grad():
        for images in tqdm(dataloader, leave=False):
            images = images.to(device)
            features = clip_model.encode_image(images)
            features = features / features.norm(dim=-1, keepdim=True)
            all_features.append(features.cpu())
    return torch.cat(all_features, dim=0)


def main():
    parser = argparse.ArgumentParser(description='Extract ImageNet CLIP features for CovCLIP')
    parser.add_argument('--imagenet-dir', type=str,
                        default='/media/data2/fbh/datasets/imagenet/images/train',
                        help='Path to ImageNet training images')
    parser.add_argument('--save-path', type=str,
                        default=None,
                        help='Path to save features (auto-generated if not specified)')
    parser.add_argument('--backbone', type=str, default='ViT-B/32',
                        choices=['ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'RN50', 'RN101'],
                        help='CLIP backbone to use')
    parser.add_argument('--batch-size', type=int, default=512,
                        help='Batch size for feature extraction')
    parser.add_argument('--num-workers', type=int, default=8,
                        help='Number of data loading workers')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use')
    parser.add_argument('--resume-class', type=int, default=0,
                        help='Resume from this class index (for interrupted runs)')
    parser.add_argument('--checkpoint-path', type=str, default=None,
                        help='Path to save/load checkpoint for resume')
    args = parser.parse_args()

    # Auto-generate save path
    if args.save_path is None:
        backbone_name = args.backbone.replace('/', '_').lower()
        save_dir = '/media/data2/fbh/CovCLIP/features/images/clip_b32'
        os.makedirs(save_dir, exist_ok=True)
        args.save_path = os.path.join(save_dir, f'clip_b32_semanticfs_imagenet_train_features.pt')

    # Checkpoint path for resume
    if args.checkpoint_path is None:
        args.checkpoint_path = args.save_path.replace('.pt', '_checkpoint.pt')

    print(f"Configuration:")
    print(f"  Backbone: {args.backbone}")
    print(f"  ImageNet dir: {args.imagenet_dir}")
    print(f"  Save path: {args.save_path}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Device: {args.device}")
    print()

    # Load CLIP model
    print("Loading CLIP model...")
    device = args.device
    model, preprocess = clip.load(args.backbone, device=device)
    model.eval()
    print(f"Model loaded: {args.backbone}")
    print()

    # Get all class directories
    class_dirs = sorted([
        d for d in os.listdir(args.imagenet_dir)
        if os.path.isdir(os.path.join(args.imagenet_dir, d))
    ])
    print(f"Found {len(class_dirs)} classes")

    # Resume from checkpoint if exists
    all_features = []
    start_idx = 0
    if args.resume_class > 0:
        start_idx = args.resume_class
        if os.path.exists(args.checkpoint_path):
            print(f"Loading checkpoint from {args.checkpoint_path}")
            checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
            all_features = checkpoint['all_features']
            start_idx = checkpoint['next_class_idx']
            print(f"Resuming from class index {start_idx}")
        else:
            print(f"Warning: checkpoint not found, starting from class {start_idx}")

    # Extract features for each class
    print("Extracting features...")
    for idx in tqdm(range(start_idx, len(class_dirs)), initial=start_idx, total=len(class_dirs)):
        class_id = class_dirs[idx]
        class_name = f'semanticfs_imagenet_{idx}'

        # Create dataset for this class
        dataset = ImageNetClassDataset(args.imagenet_dir, class_id, preprocess)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=True
        )

        # Extract features
        features = extract_features_for_class(model, dataloader, device)

        all_features.append({
            'name_class': class_name,
            'features': features
        })

        # Save checkpoint every 100 classes
        if (idx + 1) % 100 == 0:
            torch.save({
                'all_features': all_features,
                'next_class_idx': idx + 1
            }, args.checkpoint_path)

    # Save final result
    print(f"\nSaving features to {args.save_path}")
    torch.save(all_features, args.save_path)

    # Remove checkpoint after successful completion
    if os.path.exists(args.checkpoint_path):
        os.remove(args.checkpoint_path)

    # Print summary
    print("\n" + "="*50)
    print("Extraction Complete!")
    print("="*50)
    print(f"Total classes: {len(all_features)}")
    print(f"Feature shape (class 0): {all_features[0]['features'].shape}")
    print(f"Feature dtype: {all_features[0]['features'].dtype}")
    print(f"Saved to: {args.save_path}")
    print()

    # Verify format
    print("Verifying format...")
    loaded = torch.load(args.save_path, map_location='cpu')
    assert len(loaded) == 1000, f"Expected 1000 classes, got {len(loaded)}"
    assert loaded[0]['name_class'] == 'semanticfs_imagenet_0', f"Unexpected name_class: {loaded[0]['name_class']}"
    assert loaded[0]['features'].shape[1] == 512, f"Expected 512-dim features, got {loaded[0]['features'].shape[1]}"
    print("Format verification passed!")


if __name__ == '__main__':
    main()
