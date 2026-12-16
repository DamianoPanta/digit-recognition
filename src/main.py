import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


train_set = datasets.MNIST(
    root="../data/", train=True, download=True, transform=transforms.ToTensor()
)
test_set = datasets.MNIST(
    root="../data/", train=False, download=True, transform=transforms.ToTensor()
)

# fix seeds for reproducible results
generator = torch.Generator().manual_seed(42)

train_set, validation_set = random_split(train_set, [50000, 10000], generator)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
validation_loader = DataLoader(validation_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
