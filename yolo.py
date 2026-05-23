!pip install -U torch torchvision ultralytics typing_extensions

import torch
import torch.nn as nn
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
import sys
from pathlib import Path

class EfficientChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, 1, c)
        y = self.conv(y).view(b, c, 1, 1)
        return x * self.sigmoid(y)


class CoordinateAttention(nn.Module):
    def __init__(self, channels, reduction=32):
        super().__init__()
        temp_c = max(8, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channels, temp_c, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(temp_c)
        self.act = nn.SiLU()
        self.conv_h = nn.Conv2d(temp_c, channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(temp_c, channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.sigmoid(self.conv_h(x_h))
        a_w = self.sigmoid(self.conv_w(x_w))
        return x * a_h * a_w


class AttentionFusionBlock(nn.Module):
    """Residual block with ECA + Coordinate Attention fusion."""
    def __init__(self, c1=None, c2=None):
        super().__init__()
        if c1 is None:
            self.block = None
            self.channel_attn = None
            self.coord_attn = None
            self.channels = None
        else:
            if c2 is None:
                c2 = c1
            assert c1 == c2, f"AttentionFusionBlock requires c1==c2, got c1={c1}, c2={c2}"
            self.channels = c1
            self._build_block(c1)

    def _build_block(self, c1):
        expansion = 2
        hidden_dim = c1 * expansion

        self.block = nn.Sequential(
            nn.Conv2d(c1, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 5, 1, 2, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, c1, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c1),
        )
        self.channel_attn = EfficientChannelAttention(c1)
        self.coord_attn = CoordinateAttention(c1)

    def forward(self, x):
        if self.block is None:
            c1 = x.shape[1]
            self.channels = c1
            self._build_block(c1)

        identity = x
        out = self.block(x)
        out = self.channel_attn(out)
        out = self.coord_attn(out)
        return identity + out

current_module = sys.modules[__name__]
setattr(tasks, 'AttentionFusionBlock', AttentionFusionBlock)
setattr(tasks, 'EfficientChannelAttention', EfficientChannelAttention)
setattr(tasks, 'CoordinateAttention', CoordinateAttention)
setattr(current_module, 'AttentionFusionBlock', AttentionFusionBlock)
setattr(current_module, 'EfficientChannelAttention', EfficientChannelAttention)
setattr(current_module, 'CoordinateAttention', CoordinateAttention)

MODEL_YAML = 'AFByolo.yaml'
DATA_YAML = 'data.yaml'

model = YOLO(MODEL_YAML)

results = model.train(
    data=DATA_YAML,
    pretrained=False,
    epochs=150,
    imgsz=640,
    batch=16,
    optimizer='AdamW',
    lr0=0.0025,              
    lrf=0.00005,             
    momentum=0.937,
    weight_decay=0.0005,
    cos_lr=True,
    warmup_epochs=15,        
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,
    box=12.0,                
    cls=0.5,                 
    dfl=3.5,                 
    augment=False,           
    patience=150,            
    save_period=20,          
    verbose=True,
    workers=8,               
    amp=True,                
)
