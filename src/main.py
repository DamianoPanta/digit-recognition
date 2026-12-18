import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# --- DATASET ---
full_train = datasets.MNIST(
    root="../data/", train=True, download=True, transform=transforms.ToTensor()
)
test_set = datasets.MNIST(
    root="../data/", train=False, download=True, transform=transforms.ToTensor()
)

print(full_train[0][0].size())

# fix seeds for reproducible results
generator = torch.Generator().manual_seed(42)

val_size = 10000
train_size = len(full_train) - val_size
train_set, validation_set = random_split(full_train, [train_size, val_size], generator)

b_size = 128
train_loader = DataLoader(train_set, batch_size=b_size, shuffle=True)
validation_loader = DataLoader(validation_set, batch_size=b_size, shuffle=False)
test_loader = DataLoader(test_set, batch_size=b_size, shuffle=False)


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

# the convolution expect a tensor of size 4 (batch, channel, height, width)
print(model(train_set[0][0].unsqueeze(0).to(device)))


# --- TRAINING ---
epochs = 20

optimizer = torch.optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()

for epoch in range(epochs):
    model.train()  # only act on dropout, not gradient computation

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()  # ensure gradients are reset

        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()  # compute the gradients
        optimizer.step()  # update model weights

    val_loss = 0.0
    correct = 0.0
    model.eval()
    for images, labels in validation_loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        val_loss += criterion(logits, labels).item() * images.size(0)

        preds = logits.argmax(1)
        correct += (preds == labels).sum().item()

    print(epoch + 1)
    print(val_loss / val_size)
    print(correct / val_size)


# -- FINAL EVALUATIOM --
# not yet useful since I don't use the validation set yet

model.eval()
all_preds, all_targets = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        logits = model(images)

        preds = logits.argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(labels.numpy())

all_preds = np.concatenate(all_preds)
all_targets = np.concatenate(all_targets)

test_acc = (all_preds == all_targets).mean()
print(test_acc)
