from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights

"""
Defines image augmentations used for training set.

Gives CIWA dataset class with applied augmentations and necessary 
preprocessing transforms for resnet50 on imagenet.
"""

def random_resize_crop(size=224, scale=(0.7, 1.0), ratio=(0.75, 4 / 3)):
    """Create a random crop resized to the requested output size."""
    return transforms.RandomResizedCrop(
        size=size, scale=scale, ratio=ratio, antialias=True
    )


def random_horizontal_flip(p=0.5):
    """Create a horizontal flip applied with probability p."""
    return transforms.RandomHorizontalFlip(p=p)


def color_jitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.0):
    """Create random adjustments to image color and lighting."""
    return transforms.ColorJitter(
        brightness=brightness, contrast=contrast, saturation=saturation, hue=hue
    )


def imagenet_normalize():
    """Standardize an RGB float tensor already scaled to [0, 1].

    Apply transforms.ToTensor() before this transform when loading PIL images.
    """
    return transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )

class CIWADataset(Dataset):
    """Load images from root/<class>/{train,valid,test}/ on demand.

    Labels follow alphabetically sorted class directory names, shared across
    splits. 
    
    Training uses random augmentations.
    Validation and testing use default preprocessing. 

    Pass transform to override the default preprocessing.
    """

    def __init__(self, root=None, split="train", transform=None):
        if split not in {"train", "valid", "test"}:
            raise ValueError("split must be 'train', 'valid', or 'test'.")

        self.root = (
            Path(root) if root is not None
            else Path(__file__).resolve().parents[1] / "data"
        )
        self.split = split
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")

        self.classes = sorted(
            path.name for path in self.root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        self.class_to_idx = {
            name: index for index, name in enumerate(self.classes)
        }
        self.samples = []
        extensions = {".jpg", ".jpeg", ".png"}
        for class_name in self.classes:
            split_dir = self.root / class_name / split
            if not split_dir.is_dir():
                raise FileNotFoundError(f"Split directory not found: {split_dir}")
            self.samples.extend(
                (path, self.class_to_idx[class_name])
                for path in sorted(split_dir.rglob("*"))
                if path.is_file() and path.suffix.lower() in extensions
            )

        if not self.samples:
            raise ValueError(f"No images found for split '{split}' in {self.root}")

        self.targets = [label for _, label in self.samples]

        # use transform from parameter
        if transform is not None:
            self.transform = transform

        # apply image transforms (augmentations) on training set
        elif split == "train":
            self.transform = transforms.Compose([
                random_resize_crop(),
                random_horizontal_flip(),
                color_jitter(),
                transforms.ToTensor(),
                imagenet_normalize(),
            ])

        # use default preprocessing transforms on validation/test sets
        else:
            self.transform = ResNet50_Weights.IMAGENET1K_V2.transforms()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, label
