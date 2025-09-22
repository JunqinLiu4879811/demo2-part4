# train.py
import os, time, argparse, torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from model import VAE, vae_loss
from dataset import BrainSliceDataset, fallback_mnist

def save_recon_grid(model, loader, device, out="outputs/recon.png", k=8):
    model.eval()
    x = next(iter(loader))[:k].to(device)
    with torch.no_grad():
        xhat, _, _ = model(x)
    grid = torch.cat([x, xhat], dim=0)              # 先拼接原图与重建
    grid = make_grid(grid, nrow=k, pad_value=1.0)   # 上面k行原图，下面k行重建
    save_image(grid, out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="/home/groups/comp3710/OASIS_preprocessed")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--z", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--recon", choices=["bce","mse"], default="bce")
    ap.add_argument("--local", action="store_true", help="本地冒烟：用MNIST代替OASIS")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    os.makedirs("outputs", exist_ok=True)

    if args.local:
        ds = fallback_mnist(size=128, train=True)
    else:
        ds = BrainSliceDataset(args.root, size=128, max_files=args.max_files)
        if len(ds) == 0:   # 容错：没找到图像就退回 MNIST
            print("[Warn] No images found under", args.root, "— using MNIST fallback.")
            ds = fallback_mnist(size=128, train=True)

    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, pin_memory=True)

    vae = VAE(z_dim=args.z).to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=args.lr)

    t0 = time.time()
    for ep in range(1, args.epochs+1):
        vae.train()
        total=rec_v=kl_v=n=0.0
        for x in dl:
            x = x.to(device, non_blocking=True)     # [B,1,128,128]
            xhat, mu, logv = vae(x)
            loss, rec, kl = vae_loss(x, xhat, mu, logv, recon=args.recon)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            b = x.size(0); n += b
            total += loss.item()*b; rec_v += rec.item()*b; kl_v += kl.item()*b
        print(f"Epoch {ep:03d}/{args.epochs} | loss {total/n:.4f} | rec {rec_v/n:.4f} | kl {kl_v/n:.4f}")

    torch.save(vae.state_dict(), "outputs/vae.pt")
    print(f"Done in {time.time()-t0:.1f}s on {device}")

    # 保存一张重建对比图
    save_recon_grid(vae, dl, device, out="outputs/recon.png", k=8)
    print("Saved:", "outputs/vae.pt & outputs/recon.png")

if __name__ == "__main__":
    main()
