# dataset.py
import os, glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class BrainSliceDataset(Dataset):
    """
    从 root 目录递归收集 *.png/*.jpg，读成 1×128×128 的灰度图，数值归一化到 [0,1]。
    本地没有数据时，可先用 MNIST 做冒烟（见下面的 helper）。
    """
    def __init__(self, root: str, size: int = 128, max_files: int | None = None):
        self.paths = []
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            self.paths += glob.glob(os.path.join(root, "**", ext), recursive=True)
        if max_files:
            self.paths = self.paths[:max_files]

        self.tf = T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((size, size), antialias=True),
            T.ToTensor(),              # -> [0,1], shape: 1×H×W
        ])

    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.tf(img)              # 1×128×128, float32 in [0,1]
        return x

def fallback_mnist(size: int = 128, train: bool = True):
    """
    没有 OASIS 图像时，本地冒烟使用：返回一个 torchvision MNIST 数据集，
    输出 shape 同样是 1×size×size、[0,1]。
    """
    from torchvision.datasets import MNIST
    import torchvision.transforms as T
    tf = T.Compose([
        T.Resize((size, size), antialias=True),
        T.ToTensor()
    ])
    ds = MNIST(root="./data", train=train, download=True, transform=tf)
    # 只要图像，不要标签
    class _Wrap(Dataset):
        def __len__(self): return len(ds)
        def __getitem__(self, i): return ds[i][0]
    return _Wrap()
