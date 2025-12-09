import os
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, Dataset
from sklearn.model_selection import train_test_split


SEED = 429

## Resnet-18 Constants
IMG_SIZE = 224
BATCH_SIZE = 32
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def get_transforms(mode='train'):
    """
    Returns the necessary transforms for ResNet-18.
    """
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),  
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    elif mode in ['val', 'test']:
        ## Standard evaluation transforms (used for validation and the original test set)
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    elif mode == 'custom_test':
        ## To handle the dataset shift/differing distributions
        ## Center the content and lightly adjust brightness/contrast before feeding to the model.
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    else:
        raise ValueError(f"Unknown mode: {mode}")

def get_dataloaders(data_dir, batch_size=BATCH_SIZE, num_workers=2):
    """
    Loads the ASL Alphabet dataset, creates a stratified 80/20 split,
    and returns train and validation dataloaders.
    """
    train_dir = os.path.join(data_dir, 'asl_alphabet_train/asl_alphabet_train')
    
    
    if not os.path.exists(train_dir):
        train_dir = os.path.join(data_dir, 'asl_alphabet_train')

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Could not find training directory at {train_dir}")
    
    full_train = datasets.ImageFolder(root=train_dir, transform=get_transforms('train'))
    
    ## Build stratified split (80/20) with fixed seed =429
    indices = np.arange(len(full_train))
    labels = np.array(full_train.targets) # ASL labels
    
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=SEED
    )
    
    ## Create Subsets
 
    train_dataset_full = datasets.ImageFolder(root=train_dir, transform=get_transforms('train'))
    val_dataset_full = datasets.ImageFolder(root=train_dir, transform=get_transforms('val'))
    
    train_subset = Subset(train_dataset_full, train_idx)
    val_subset = Subset(val_dataset_full, val_idx)
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, full_train.classes

def get_test_loader(data_dir, batch_size=BATCH_SIZE, num_workers=2, class_names=None):
    """
    Loads the test dataset.
    
    Supports if the test dataset matches the format of the training dataset and there is one subdirectory per class.
    Also handles if the test dataset is a flat folder of images named like "A_test.jpg", "B_test.jpg", "nothing_test.jpg", "space_test.jpg"
    """
    test_dir = os.path.join(data_dir, 'asl_alphabet_test/asl_alphabet_test')

    if not os.path.exists(test_dir):
        test_dir = os.path.join(data_dir, 'asl_alphabet_test')
    
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Could not find test directory at {test_dir}")

    ## If the directory contains subfolders, fall back to standard ImageFolder behaviour
    has_subdirs = any(os.path.isdir(os.path.join(test_dir, entry)) for entry in os.listdir(test_dir))
    if has_subdirs:
        test_dataset = datasets.ImageFolder(root=test_dir, transform=get_transforms('test'))
    else:
        ## Flat folder case: build a small custom dataset that infers labels from filenames.
        from PIL import Image

        ## Build class_to_idx mapping consistent with training set, if provided
        class_to_idx = None
        if class_names is not None:
            class_to_idx = {name: idx for idx, name in enumerate(class_names)}

        class ASLFlatTestDataset(Dataset):
            def __init__(self, root, transform=None, class_to_idx=None):
                self.root = root
                self.transform = transform
                self.class_to_idx = dict(class_to_idx) if class_to_idx is not None else {}
                self.samples = []

                for fname in os.listdir(root):
                    lower = fname.lower()
                    if not lower.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                        continue

                    ## Logic for 'A_test.jpg' -> 'A', 'nothing_test.jpg' -> 'nothing'
                    base = os.path.splitext(fname)[0]
                    label_name = base.split('_')[0]

                    if self.class_to_idx:
                        if label_name not in self.class_to_idx:
                            ## Ignore files whose labels we can't map to training classes
                            continue
                        label_idx = self.class_to_idx[label_name]
                    else:
                        ## Build mapping
                        if label_name not in self.class_to_idx:
                            self.class_to_idx[label_name] = len(self.class_to_idx)
                        label_idx = self.class_to_idx[label_name]

                    path = os.path.join(root, fname)
                    self.samples.append((path, label_idx))

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, idx):
                path, label = self.samples[idx]
                image = Image.open(path).convert('RGB')
                if self.transform is not None:
                    image = self.transform(image)
                return image, label

        test_dataset = ASLFlatTestDataset(
            root=test_dir,
            transform=get_transforms('test'),
            class_to_idx=class_to_idx,
        )

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return test_loader

if __name__ == "__main__":
    ## Test the loading
    print("Testing data loading...")
    try:
        train_loader, val_loader, classes = get_dataloaders('./asl-alphabet')
        print(f"Classes: {len(classes)}")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print("Data loading successful!")
    except Exception as e:
        print(f"Error: {e}")
