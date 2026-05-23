import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import torchvision
import torchvision.transforms as transforms
from torchvision import datasets

from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split

import numpy as np
import cv2

from PIL import Image

from tqdm import tqdm

import matplotlib.pyplot as plt

# DEVICE


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(device)

# NORMALIZATION

mean = [0.5071, 0.4867, 0.4408]

std  = [0.2675, 0.2565, 0.2761]


# TRAIN TRANSFORMS


train_transform = transforms.Compose([

    transforms.RandomCrop(32, padding=4),

    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

    transforms.Normalize(mean, std)

])


# TEST TRANSFORMS


test_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(mean, std)

])


# CLAHE CONTRAST ENHANCEMENT


def contrast_enhance(img):

    img_np = np.array(img)

    lab = cv2.cvtColor(
        img_np,
        cv2.COLOR_RGB2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )

    cl = clahe.apply(l)

    enhanced = cv2.merge((cl, a, b))

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2RGB
    )

    enhanced = Image.fromarray(enhanced)

    return enhanced


# CUSTOM DATASET


class DualInputCIFAR100(Dataset):

    def __init__(self, train=True):

        self.train = train

        self.dataset = datasets.CIFAR100(
            root="./data",
            train=train,
            download=True
        )

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, idx):

        img, label = self.dataset[idx]

        # Expert 1 Input (RGB)

        if self.train:

            rgb_img = train_transform(img)

        else:

            rgb_img = test_transform(img)

        # Expert 2 Input (CLAHE)

        enhanced_img = contrast_enhance(img)

        if self.train:

            enhanced_img = train_transform(
                enhanced_img
            )

        else:

            enhanced_img = test_transform(
                enhanced_img
            )

        return rgb_img, enhanced_img, label


# DATASETS


full_train_dataset = DualInputCIFAR100(
    train=True
)

test_dataset = DualInputCIFAR100(
    train=False
)


# TRAIN / VALIDATION SPLIT


train_size = int(
    0.9 * len(full_train_dataset)
)

val_size = len(full_train_dataset) - train_size

train_dataset, val_dataset = random_split(

    full_train_dataset,

    [train_size, val_size]

)


# DATALOADERS

train_loader = DataLoader(

    train_dataset,

    batch_size=128,

    shuffle=True

)

val_loader = DataLoader(

    val_dataset,

    batch_size=128,

    shuffle=False

)

test_loader = DataLoader(

    test_dataset,

    batch_size=128,

    shuffle=False

)


# EXPERT CNN

class ExpertCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            # -------------------------
            # BLOCK 1
            # -------------------------

            nn.Conv2d(
                3,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.Conv2d(
                64,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Dropout(0.2),

            # -------------------------
            # BLOCK 2
            # -------------------------

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.Conv2d(
                128,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Dropout(0.3),

            # -------------------------
            # BLOCK 3
            # -------------------------

            nn.Conv2d(
                128,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(256),

            nn.ReLU(),

            nn.AdaptiveAvgPool2d(1)

        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.4),

            nn.Linear(256, 100)

        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# MIXTURE OF EXPERTS MODEL


class MoEModel(nn.Module):

    def __init__(self):

        super().__init__()

        # -------------------------
        # Expert 1
        # -------------------------

        self.expert1 = ExpertCNN()

        # -------------------------
        # Expert 2
        # -------------------------

        self.expert2 = ExpertCNN()

        # -------------------------
        # Learnable Fusion Weights
        # -------------------------

        self.w1 = nn.Parameter(
            torch.tensor(0.5)
        )

        self.w2 = nn.Parameter(
            torch.tensor(0.5)
        )

    def forward(

        self,

        rgb_img,

        enhanced_img

    ):

        out1 = self.expert1(rgb_img)

        out2 = self.expert2(enhanced_img)

        # -------------------------
        # NORMALIZED FUSION WEIGHTS
        # -------------------------

        weights = torch.softmax(

            torch.stack([
                self.w1,
                self.w2
            ]),

            dim=0

        )

        # -------------------------
        # SIGMA FUSION
        # -------------------------

        output = (

            weights[0] * out1 +

            weights[1] * out2

        )

        return output


# MODEL


model = MoEModel().to(device)


# LOSS FUNCTION


criterion = nn.CrossEntropyLoss()


# OPTIMIZER


optimizer = optim.AdamW(

    model.parameters(),

    lr=0.001,

    weight_decay=1e-4

)


# LEARNING RATE SCHEDULER


scheduler = optim.lr_scheduler.CosineAnnealingLR(

    optimizer,

    T_max=80

)


# TRAINING FUNCTION


def train_model(

    model,

    train_loader,

    val_loader,

    epochs=80

):

    history = {

        "train_loss": [],
        "train_acc": [],

        "val_loss": [],
        "val_acc": []

    }

    best_val_acc = 0

    for epoch in range(epochs):

        # TRAINING

        model.train()

        train_loss = 0

        correct = 0

        total = 0

        loop = tqdm(train_loader)

        for rgb_img, enhanced_img, labels in loop:

            rgb_img = rgb_img.to(device)

            enhanced_img = enhanced_img.to(device)

            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(
                rgb_img,
                enhanced_img
            )

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

            _, preds = torch.max(
                outputs,
                1
            )

            correct += (
                preds == labels
            ).sum().item()

            total += labels.size(0)

            loop.set_description(
                f"Epoch [{epoch+1}/{epochs}]"
            )

        train_acc = 100 * correct / total

        train_loss /= len(train_loader)

        # VALIDATION

        model.eval()

        val_loss = 0

        correct = 0

        total = 0

        with torch.no_grad():

            for rgb_img, enhanced_img, labels in val_loader:

                rgb_img = rgb_img.to(device)

                enhanced_img = enhanced_img.to(device)

                labels = labels.to(device)

                outputs = model(
                    rgb_img,
                    enhanced_img
                )

                loss = criterion(
                    outputs,
                    labels
                )

                val_loss += loss.item()

                _, preds = torch.max(
                    outputs,
                    1
                )

                correct += (
                    preds == labels
                ).sum().item()

                total += labels.size(0)

        val_acc = 100 * correct / total

        val_loss /= len(val_loader)

        scheduler.step()

        # SAVE BEST MODEL

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(

                model.state_dict(),

                "best_moe_model.pth"

            )

            print("Best model saved!")

        # STORE HISTORY

        history["train_loss"].append(train_loss)

        history["train_acc"].append(train_acc)

        history["val_loss"].append(val_loss)

        history["val_acc"].append(val_acc)

        # PRINT RESULTS

        print(

            f"Train Loss: {train_loss:.4f} | "

            f"Train Acc: {train_acc:.2f}% | "

            f"Val Loss: {val_loss:.4f} | "

            f"Val Acc: {val_acc:.2f}%"

        )

    return history


# TEST FUNCTION


def evaluate_model(model, loader):

    model.eval()

    correct = 0

    total = 0

    with torch.no_grad():

        for rgb_img, enhanced_img, labels in loader:

            rgb_img = rgb_img.to(device)

            enhanced_img = enhanced_img.to(device)

            labels = labels.to(device)

            outputs = model(
                rgb_img,
                enhanced_img
            )

            _, preds = torch.max(
                outputs,
                1
            )

            correct += (
                preds == labels
            ).sum().item()

            total += labels.size(0)

    accuracy = 100 * correct / total

    print(
        f"Test Accuracy: {accuracy:.2f}%"
    )


# TRAIN MODEL


history = train_model(

    model,

    train_loader,

    val_loader,

    epochs=80

)


# LOAD BEST MODEL


model.load_state_dict(

    torch.load("best_moe_model.pth")

)

# TEST MODEL

evaluate_model(
    model,
    test_loader
)

# TRAINING CURVES

plt.figure(figsize=(12,5))

# LOSS CURVES

plt.subplot(1,2,1)

plt.plot(
    history["train_loss"],
    label="Train Loss"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss"
)

plt.title("Loss Curves")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

# ACCURACY CURVES

plt.subplot(1,2,2)

plt.plot(
    history["train_acc"],
    label="Train Accuracy"
)

plt.plot(
    history["val_acc"],
    label="Validation Accuracy"
)

plt.title("Accuracy Curves")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.tight_layout()

plt.show()

# VISUALIZE EXPERT PREDICTIONS

model.eval()

classes = full_train_dataset.dataset.classes

# GET TEST BATCH

rgb_imgs, enhanced_imgs, labels = next(
    iter(test_loader)
)

rgb_imgs = rgb_imgs.to(device)

enhanced_imgs = enhanced_imgs.to(device)

labels = labels.to(device)

# SELECT SAMPLE

idx = 0

rgb_input = rgb_imgs[idx].unsqueeze(0)

enhanced_input = enhanced_imgs[idx].unsqueeze(0)

label = labels[idx]

# EXPERT OUTPUTS


with torch.no_grad():

    out1 = model.expert1(rgb_input)

    out2 = model.expert2(enhanced_input)

    weights = torch.softmax(

        torch.stack([
            model.w1,
            model.w2
        ]),

        dim=0

    )

    final_out = (

        weights[0] * out1 +

        weights[1] * out2

    )

# PREDICTIONS

pred1 = torch.argmax(
    out1,
    dim=1
).item()

pred2 = torch.argmax(
    out2,
    dim=1
).item()

final_pred = torch.argmax(
    final_out,
    dim=1
).item()

# DENORMALIZE IMAGES

mean_np = np.array(mean)

std_np = np.array(std)

rgb_display = rgb_input.squeeze().cpu().numpy()

rgb_display = rgb_display.transpose((1,2,0))

rgb_display = std_np * rgb_display + mean_np

rgb_display = np.clip(
    rgb_display,
    0,
    1
)

enhanced_display = enhanced_input.squeeze().cpu().numpy()

enhanced_display = enhanced_display.transpose((1,2,0))

enhanced_display = std_np * enhanced_display + mean_np

enhanced_display = np.clip(
    enhanced_display,
    0,
    1
)

# DISPLAY IMAGES

fig, axes = plt.subplots(
    1,
    2,
    figsize=(10,5)
)

# RGB EXPERT

axes[0].imshow(rgb_display)

axes[0].set_title(

    f"Expert 1 (RGB)\n"

    f"Prediction: {classes[pred1]}"

)

axes[0].axis("off")

# CLAHE EXPERT

axes[1].imshow(enhanced_display)

axes[1].set_title(

    f"Expert 2 (CLAHE)\n"

    f"Prediction: {classes[pred2]}"

)

axes[1].axis("off")

plt.tight_layout()

plt.show()

# FINAL OUTPUTS

print(f"True Label      : {classes[label]}")

print(f"Expert 1 Output : {classes[pred1]}")

print(f"Expert 2 Output : {classes[pred2]}")

print(f"Final MoE Output: {classes[final_pred]}")


print(

    f"Normalized Weight w1: "

    f"{weights[0].item():.4f}"

)

print(

    f"Normalized Weight w2: "

    f"{weights[1].item():.4f}"

)
