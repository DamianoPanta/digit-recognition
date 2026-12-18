import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# --- DATASET ---
train_set = datasets.MNIST(
    root="../data/", train=True, download=True, transform=transforms.ToTensor()
)
test_set = datasets.MNIST(
    root="../data/", train=False, download=True, transform=transforms.ToTensor()
)

print(train_set[0][0].size())

# fix seeds for reproducible results
generator = torch.Generator().manual_seed(42)

train_set, validation_set = random_split(train_set, [50000, 10000], generator)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
validation_loader = DataLoader(validation_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)


# --- MODEL ---
class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, 3),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(),
            nn.Linear(9216, 128),
            nn.Dropout(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.classifier(x)
        return x


model = Model()

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {num_params:,}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

print(model(train_set[0][0].unsqueeze(0).to(device)))
