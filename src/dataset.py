import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

# 7 classes from HAM10000 Dataset
SKIN_CLASSES = {
    0: ('nv', 'Melanocytic Nevi (Benign Mole)'),
    1: ('mel', 'Melanoma (Malignant Skin Cancer)'),
    2: ('bkl', 'Benign Keratosis-like Lesions'),
    3: ('bcc', 'Basal Cell Carcinoma'),
    4: ('akiec', 'Actinic Keratoses / Bowen Disease'),
    5: ('vasc', 'Vascular Lesions'),
    6: ('df', 'Dermatofibroma')
}

LABEL_TO_IDX = {v[0]: k for k, v in SKIN_CLASSES.items()}

class HAM10000Dataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.df['label_idx'] = self.df['dx'].map(LABEL_TO_IDX)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.iloc[idx]['image_id']
        img_path = os.path.join(self.img_dir, f"{img_id}.jpg")
        image = Image.open(img_path).convert('RGB')
        label = int(self.df.iloc[idx]['label_idx'])

        if self.transform:
            image = self.transform(image)
        return image, label

class SyntheticSkinDataset(Dataset):
    """Generates realistic synthetic dermoscopic-like tensor patterns for instant testing without 3GB download."""
    def __init__(self, num_samples=210, img_size=224, transform=None):
        self.num_samples = num_samples
        self.img_size = img_size
        self.transform = transform
        np.random.seed(42)
        self.labels = np.random.randint(0, 7, size=num_samples)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        label = int(self.labels[idx])
        np.random.seed(idx + label * 100)
        img = np.ones((self.img_size, self.img_size, 3), dtype=np.uint8)
        img[:, :, 0] = np.random.randint(210, 240)
        img[:, :, 1] = np.random.randint(170, 200)
        img[:, :, 2] = np.random.randint(150, 180)

        cy, cx = self.img_size // 2, self.img_size // 2
        radius = 30 + (label * 5)
        y, x = np.ogrid[:self.img_size, :self.img_size]
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2

        img[mask, 0] = max(40, 140 - label * 15)
        img[mask, 1] = max(20, 90 - label * 10)
        img[mask, 2] = max(20, 80 - label * 10)

        pil_img = Image.fromarray(img)
        if self.transform:
            pil_img = self.transform(pil_img)
        return pil_img, label

def get_transforms(img_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, val_transform

def get_federated_dataloaders(num_clients=3, batch_size=16, data_dir="data/HAM10000"):
    """Splits dataset across multiple hospital clients."""
    train_tf, val_tf = get_transforms()
    csv_path = os.path.join(data_dir, "HAM10000_metadata.csv")
    img_path = os.path.join(data_dir, "images")

    if os.path.exists(csv_path) and os.path.exists(img_path):
        full_dataset = HAM10000Dataset(csv_path, img_path, transform=train_tf)
        val_dataset = HAM10000Dataset(csv_path, img_path, transform=val_tf)
    else:
        print("[INFO] HAM10000 folder not found. Using SyntheticSkinDataset for immediate execution.")
        full_dataset = SyntheticSkinDataset(num_samples=240, transform=train_tf)
        val_dataset = SyntheticSkinDataset(num_samples=60, transform=val_tf)

    total_len = len(full_dataset)
    indices = list(range(total_len))
    np.random.seed(42)
    np.random.shuffle(indices)

    split_size = total_len // num_clients
    client_loaders = []
    for i in range(num_clients):
        start = i * split_size
        end = total_len if i == num_clients - 1 else (i + 1) * split_size
        subset = Subset(full_dataset, indices[start:end])
        client_loaders.append(DataLoader(subset, batch_size=batch_size, shuffle=True))

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return client_loaders, val_loader
