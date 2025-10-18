from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import Image
from utils.Dataset import CustomCrackDataset

def get_data_loader(image_dir, mask_dir, batch_size, train=True):
    if train:
        augmentation_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.ToTensor(),
        ])
    else:
        augmentation_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    mask_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=Image.BILINEAR),
        transforms.ToTensor(),
    ])

    dataset = CustomCrackDataset(image_dir=image_dir, mask_dir=mask_dir, transform=augmentation_transforms, mask_transform=mask_transform)

    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=0)
