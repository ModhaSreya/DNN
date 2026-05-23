import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from tqdm import tqdm

# DATA PREPROCESSING

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5071, 0.4867, 0.4408],
        std=[0.2675, 0.2565, 0.2761]
    )
])


train_dataset = torchvision.datasets.CIFAR100(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR100(
    root='./data',
    train=False,
    download=True,
    transform=transform
)


train_size = int(0.9 * len(train_dataset))
val_size = len(train_dataset) - train_size

train_dataset, val_dataset = random_split(
    train_dataset,
    [train_size, val_size]
)

BATCH_SIZE = 128

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

class ResidualConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        use_residual=True,
        dropout=0.0
    ):

        super().__init__()

        self.use_residual = use_residual and (in_channels == out_channels)

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.pool = nn.MaxPool2d(2)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # Residual connection
        if self.use_residual:
            out = out + identity

        # Extra deep conv
        out = self.conv3(out)
        out = self.bn3(out)
        out = self.relu(out)

        out = self.pool(out)

        out = self.dropout(out)

        return out


class cnnmodel(nn.Module):

    def __init__(self, num_classes=100):

        super().__init__()

        self.features = nn.Sequential(

            # 32x32
            ResidualConvBlock(
                3,
                64,
                use_residual=False,
                dropout=0.0
            ),

            # 16x16
            ResidualConvBlock(
                64,
                128,
                use_residual=False,
                dropout=0.1
            ),

            # 8x8
            ResidualConvBlock(
                128,
                256,
                use_residual=False,
                dropout=0.2
            ),

            # 4x4
            ResidualConvBlock(
                256,
                256,
                use_residual=True,
                dropout=0.3
            )
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.4),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.gap(x)

        x = self.classifier(x)

        return x

model = cnnmodel().to(device)

print(model)

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.1
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=80
)

# TRAINING FUNCTION

def train_one_epoch(model, loader):

    model.train()

    running_loss = 0

    correct = 0

    total = 0

    for images, labels in tqdm(loader):

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)

    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc

# EVALUATION FUNCTION

def evaluate(model, loader):

    model.eval()

    running_loss = 0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)

    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc

# TRAINING LOOP

EPOCHS = 80

train_losses = []

val_losses = []

train_accs = []

val_accs = []

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader
    )

    val_loss, val_acc = evaluate(
        model,
        val_loader
    )

    scheduler.step()

    train_losses.append(train_loss)

    val_losses.append(val_loss)

    train_accs.append(train_acc)

    val_accs.append(val_acc)

    print(f"Train Loss: {train_loss:.4f}")

    print(f"Train Accuracy: {train_acc:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")

    print(f"Validation Accuracy: {val_acc:.2f}%")

# TEST EVALUATION

test_loss, test_acc = evaluate(model, test_loader)

print(f"\nTest Accuracy: {test_acc:.2f}%")



import time
import torch
from torchinfo import summary

# PARAMETER COUNT

total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print(f"Total Parameters: {total_params:,}")

print(f"Trainable Parameters: {trainable_params:,}")

# MODEL SIZE

torch.save(model.state_dict(), "cnnmodel.pth")

import os

model_size = os.path.getsize("cnnmodel.pth") / (1024 * 1024)

print(f"Model Size: {model_size:.2f} MB")


# MODEL SUMMARY

summary(
    model,
    input_size=(1, 3, 32, 32)
)
