"""神经风格迁移 (Neural Style Transfer) 核心实现。

复现 Gatys et al., "Image Style Transfer Using Convolutional Neural Networks",
CVPR 2016。基于预训练 VGG19 的深度特征:
  - 内容损失: 高层特征图的均方误差;
  - 风格损失: 多层特征 Gram 矩阵(通道相关性)的均方误差;
  - 总变差(TV)正则: 抑制噪声、使结果更平滑。
通过 L-BFGS 直接优化输入图像本身, 使其同时匹配内容图的内容与风格图的风格。

仅依赖 torch / torchvision / PIL。设备使用 CPU。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import VGG19_Weights
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet 归一化参数(VGG 训练时使用)
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]

# VGG19.features 中各卷积层的索引与命名
LAYER_NAMES = {0: "conv1_1", 5: "conv2_1", 10: "conv3_1",
               19: "conv4_1", 21: "conv4_2", 28: "conv5_1"}
DEFAULT_STYLE_LAYERS = [0, 5, 10, 19, 28]   # conv1_1 ~ conv5_1
DEFAULT_CONTENT_LAYERS = [21]               # conv4_2


# ---------------- 图像 IO ----------------

def load_image(path, size=384):
    """读取图像并缩放(长边=size), 返回 [1,3,H,W] 的 [0,1] 张量。"""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    new_size = (round(h * scale), round(w * scale))
    tfm = transforms.Compose([
        transforms.Resize(new_size),
        transforms.ToTensor(),
    ])
    return tfm(img).unsqueeze(0).to(DEVICE)


def to_pil(tensor):
    """把 [1,3,H,W] 的 [0,1] 张量转回 PIL 图像。"""
    x = tensor.detach().cpu().clamp(0, 1).squeeze(0)
    return transforms.ToPILImage()(x)


# ---------------- VGG 特征提取 ----------------

class VGGFeatures(nn.Module):
    """截取 VGG19 指定层的特征图; 内部完成 ImageNet 归一化。

    可选 use_avgpool: 将 MaxPool 替换为 AvgPool(Gatys 论文建议, 结果更平滑)。
    """
    def __init__(self, layers, use_avgpool=True):
        super().__init__()
        vgg = models.vgg19(weights=VGG19_Weights.DEFAULT).features.eval()
        if use_avgpool:
            for i, m in enumerate(vgg):
                if isinstance(m, nn.MaxPool2d):
                    vgg[i] = nn.AvgPool2d(kernel_size=2, stride=2)
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg
        self.layers = set(layers)
        self.last = max(layers)
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        feats = {}
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.layers:
                feats[i] = x
            if i == self.last:
                break
        return feats


# ---------------- 损失 ----------------

def gram_matrix(feat):
    """计算 Gram 矩阵(通道间相关性), 并按特征图元素数归一化。"""
    b, c, h, w = feat.size()
    f = feat.view(c, h * w)
    G = f @ f.t()
    return G / (c * h * w)


def total_variation(img):
    """各向异性总变差: 相邻像素差的绝对值之和(对图像求, 不含归一化)。"""
    dh = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).mean()
    dw = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).mean()
    return dh + dw


# ---------------- 主流程 ----------------

def run_style_transfer(content_img, style_img,
                       style_layers=None, content_layers=None,
                       content_weight=1.0, style_weight=1e6, tv_weight=1e-3,
                       num_steps=300, init="content", use_avgpool=True,
                       log_every=50, seed=0):
    """执行风格迁移。返回 (输出张量, 损失历史 dict)。

    参数:
      content_weight / style_weight / tv_weight: 三项损失权重;
      num_steps: L-BFGS 迭代步数;
      init: 'content' 用内容图初始化, 'noise' 用随机噪声初始化;
      use_avgpool: 是否用平均池化替换最大池化。
    """
    torch.manual_seed(seed)
    style_layers = style_layers or DEFAULT_STYLE_LAYERS
    content_layers = content_layers or DEFAULT_CONTENT_LAYERS
    all_layers = sorted(set(style_layers) | set(content_layers))

    extractor = VGGFeatures(all_layers, use_avgpool=use_avgpool).to(DEVICE)

    with torch.no_grad():
        content_feats = extractor(content_img)
        style_feats = extractor(style_img)
        content_targets = {l: content_feats[l].detach() for l in content_layers}
        style_targets = {l: gram_matrix(style_feats[l]).detach() for l in style_layers}

    if init == "noise":
        gen = torch.rand_like(content_img).requires_grad_(True)
    else:
        gen = content_img.clone().requires_grad_(True)

    optimizer = torch.optim.LBFGS([gen], max_iter=num_steps, lr=1.0,
                                  line_search_fn="strong_wolfe")

    history = {"total": [], "content": [], "style": [], "tv": []}
    step = [0]

    def closure():
        with torch.no_grad():
            gen.clamp_(0, 1)
        optimizer.zero_grad()
        feats = extractor(gen)

        c_loss = sum(F.mse_loss(feats[l], content_targets[l]) for l in content_layers)
        s_loss = sum(F.mse_loss(gram_matrix(feats[l]), style_targets[l]) for l in style_layers)
        tv_loss = total_variation(gen)

        loss = content_weight * c_loss + style_weight * s_loss + tv_weight * tv_loss
        loss.backward()

        step[0] += 1
        history["total"].append(loss.item())
        history["content"].append((content_weight * c_loss).item())
        history["style"].append((style_weight * s_loss).item())
        history["tv"].append((tv_weight * tv_loss).item())
        if step[0] % log_every == 0 or step[0] == 1:
            print(f"  step {step[0]:4d} | total {loss.item():.2f} | "
                  f"content {(content_weight*c_loss).item():.2f} | "
                  f"style {(style_weight*s_loss).item():.2f}")
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        gen.clamp_(0, 1)
    return gen.detach(), history


def run_style_interpolation(content_img, style_a, style_b, alpha,
                            style_layers=None, content_layers=None,
                            content_weight=1.0, style_weight=1e6, tv_weight=1e-3,
                            num_steps=250, use_avgpool=True, seed=0):
    """两种风格之间的插值迁移。

    风格目标取两风格 Gram 矩阵的凸组合:
        G_target = (1-alpha) * G_A + alpha * G_B
    alpha=0 纯风格 A, alpha=1 纯风格 B, 中间值为两者的平滑过渡。
    """
    torch.manual_seed(seed)
    style_layers = style_layers or DEFAULT_STYLE_LAYERS
    content_layers = content_layers or DEFAULT_CONTENT_LAYERS
    all_layers = sorted(set(style_layers) | set(content_layers))
    extractor = VGGFeatures(all_layers, use_avgpool=use_avgpool).to(DEVICE)

    with torch.no_grad():
        c_feats = extractor(content_img)
        a_feats = extractor(style_a)
        b_feats = extractor(style_b)
        content_targets = {l: c_feats[l].detach() for l in content_layers}
        style_targets = {
            l: ((1 - alpha) * gram_matrix(a_feats[l])
                + alpha * gram_matrix(b_feats[l])).detach()
            for l in style_layers
        }

    gen = content_img.clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([gen], max_iter=num_steps, lr=1.0,
                                  line_search_fn="strong_wolfe")

    def closure():
        with torch.no_grad():
            gen.clamp_(0, 1)
        optimizer.zero_grad()
        feats = extractor(gen)
        c_loss = sum(F.mse_loss(feats[l], content_targets[l]) for l in content_layers)
        s_loss = sum(F.mse_loss(gram_matrix(feats[l]), style_targets[l]) for l in style_layers)
        loss = content_weight * c_loss + style_weight * s_loss + tv_weight * total_variation(gen)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        gen.clamp_(0, 1)
    return gen.detach()
