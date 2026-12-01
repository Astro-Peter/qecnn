import json
import math
import tempfile
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from support import ROOT, TRAIN_COUNT, FramePairs, TrainingViews, compare_with_reference


MODE = "evaluate"
WEIGHTS = ROOT / "restoration.pt"
RESULTS = ROOT / "results.json"
TRAINING_OUTPUT = None
INPUT_IMAGE = ROOT / "decoded.png"
OUTPUT_IMAGE = ROOT / "restored.png"
CPU_THREADS = 3
AUGMENT_TRAINING = True
EPOCHS = 24


class ConvPair(nn.Sequential):
    def __init__(self, inputs: int, outputs: int):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(outputs, outputs, 3, padding=1),
            nn.LeakyReLU(0.1),
        )


class DecoderBlock(nn.Module):
    def __init__(self, inputs: int, skip_channels: int):
        super().__init__()
        self.project = nn.Conv2d(inputs, skip_channels, 1)
        self.fuse = ConvPair(2 * skip_channels, skip_channels)

    def forward(self, features: Tensor, skip: Tensor) -> Tensor:
        up = F.interpolate(self.project(features), size=skip.shape[-2:],
                           mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((skip, up), dim=1))


class ReconstructionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.full = ConvPair(3, 24)
        self.down_half = nn.Conv2d(24, 48, 3, stride=2, padding=1)
        self.half_features = ConvPair(48, 48)
        self.down_quarter = nn.Conv2d(48, 96, 3, stride=2, padding=1)
        self.bottleneck = ConvPair(96, 96)
        self.decode_half = DecoderBlock(96, 48)
        self.decode_full = DecoderBlock(48, 24)
        self.to_rgb = nn.Conv2d(24, 3, 3, padding=1)
        nn.init.zeros_(self.to_rgb.weight)
        nn.init.zeros_(self.to_rgb.bias)

    def forward(self, compressed):
        height, width = compressed.shape[-2:]
        margin = min(16, 4 * max(0, (min(height, width) - 3) // 4))
        padded = F.pad(compressed, (margin,) * 4, mode="reflect")
        full = self.full(2 * padded - 1)
        half = self.half_features(self.down_half(full))
        quarter = self.bottleneck(self.down_quarter(half))
        decoded = self.decode_full(self.decode_half(quarter, half), full)
        restored = (padded + self.to_rgb(decoded)).clamp(0, 1)
        return restored[..., margin:margin + height, margin:margin + width]


@torch.inference_mode()
def restore_rgb(model, compressed, first=None):
    model.eval()
    total = model(compressed) if first is None else first.clone()
    for flip in (False, True):
        image = compressed.flip((-1,)) if flip else compressed
        for turns in range(4):
            if not flip and turns == 0:
                continue
            rotated = torch.rot90(image, turns, (-2, -1)).contiguous()
            prediction = torch.rot90(model(rotated), -turns, (-2, -1))
            total += prediction.flip((-1,)) if flip else prediction
    return total.div_(8)


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path):
    model = ReconstructionUNet().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model.eval()


def psnr(image, clean):
    return -10 * math.log10(F.mse_loss(image, clean).item() + 1e-10)


def write_examples(examples, path):
    header = np.full((32, examples[0].shape[1], 3), 24, dtype=np.uint8)
    labels = ("Decoded", "U-Net (8 orientations)", "Original")
    column_width = header.shape[1] // len(labels)
    for column, label in enumerate(labels):
        cv2.putText(header, label, (column * column_width + 12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    image = cv2.cvtColor(np.vstack([header, *examples]), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")
    print(f"Saved examples to {path}", flush=True)


@torch.inference_mode()
def evaluate(model, frames, indices, example_path=None):
    model.eval()
    device = next(model.parameters()).device
    rows = []
    examples = []
    for i in indices:
        compressed, clean = frames.pair(i)
        compressed = compressed.unsqueeze(0).to(device)
        clean = clean.unsqueeze(0).to(device)
        first = model(compressed)
        restored = restore_rgb(model, compressed, first)
        row = {"frame": i, "compressed_db": psnr(compressed[:, :3], clean), "unet_db": psnr(first, clean),
               "ensemble_db": psnr(restored, clean)}
        rows.append(row)
        if example_path is not None and i in (0, 49, 99):
            triplet = torch.cat((compressed[0, :3], restored[0], clean[0]), dim=-1)
            examples.append((triplet * 255).round().byte().permute(1, 2, 0).cpu().numpy())
    if examples:
        write_examples(examples, example_path)
    means = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "frame"}
    return {"mean": means, "frames": rows}


def benchmark(weights, output):
    started = monotonic()
    frames = FramePairs(test=True)
    if len(frames) != 100:
        raise ValueError("Expected all 100 benchmark frames")
    device = select_device()
    print(f"Evaluating {weights} on {device}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = load_model(weights).to(device)
    example_path = output.with_name("examples.png") if output is not None else None
    report = evaluate(model, frames, range(len(frames)), example_path)
    compare_with_reference(report)
    means = report["mean"]
    peak_gpu_memory_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
    report.update(
        weights=weights.name,
        test_frames=len(frames),
        psnr_enh=means["ensemble_db"],
        time_spent=monotonic() - started,
        peak_gpu_memory_gb=peak_gpu_memory_gb,
    )
    if output is not None:
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Test ({len(frames)} images): one pass {means['unet_db']:.5f}, "
          f"eight passes {means['ensemble_db']:.5f} dB")
    return report


def fit(model, views, validate, checkpoint):
    device = next(model.parameters()).device
    criterion = nn.MSELoss()
    rng = np.random.default_rng(129)
    optimizer = torch.optim.Adam(model.parameters(), lr=7e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=5e-5)
    best = None
    pending = checkpoint.with_suffix(".tmp")
    for epoch in range(1, EPOCHS + 1):
        started = monotonic()
        total_loss = torch.zeros((), device=device)
        model.train()
        for batch, (inputs, targets) in enumerate(views.batches(rng, 8), start=1):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs.to(device))
            loss = criterion(prediction, targets.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.detach()
            if batch == 1 or batch % 25 == 0:
                print(f"Epoch {epoch}/{EPOCHS}, batch {batch}, mean MSE {total_loss.item() / batch:.6f}, "
                      f"{monotonic() - started:.1f}s", flush=True)
        print(f"Epoch {epoch}/{EPOCHS} complete, {batch} batches, mean MSE {total_loss.item() / batch:.6f}, "
              f"{monotonic() - started:.1f}s", flush=True)
        schedule.step()
        if epoch % 4 == 0:
            score = validate(model)
            if not math.isfinite(score):
                raise ValueError(f"Nonfinite validation PSNR at epoch {epoch}")
            if best is None or score > best["validation_db"]:
                weights = {name: tensor.to("cpu", copy=True) for name, tensor in model.state_dict().items()}
                best = dict(model=weights, epoch=epoch, validation_db=score)
                torch.save(best, pending)
                pending.replace(checkpoint)
                print(f"Saved checkpoint to {checkpoint}", flush=True)
            print(f"Epoch {epoch}/{EPOCHS} validation PSNR: {score:.5f} dB (best {best['validation_db']:.5f} dB)",
                  flush=True)
    model.load_state_dict(best["model"])
    return best


def train(output, *, augment=True, mirror=True):
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="restoration-", dir=ROOT))
    else:
        output.mkdir(parents=True, exist_ok=False)
    device = select_device()
    print(f"Full-frame training on {device} in {output}", flush=True)
    torch.manual_seed(129)
    model = ReconstructionUNet().to(device, memory_format=torch.channels_last)
    frames = FramePairs()
    views = TrainingViews(frames, augment=augment, mirror=mirror)

    def validate(candidate):
        return evaluate(candidate, frames, range(TRAIN_COUNT, len(frames)))["mean"]["ensemble_db"]

    weights = output / "restoration.pt"
    fit(model, views, validate, weights)
    return benchmark(weights, output / "results.json")


def enhance(weights, source, destination):
    if destination.suffix.lower() != ".png":
        raise ValueError(f"Expected a PNG output path, got {destination}")
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read {source}")
    image = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255
    restored = restore_rgb(load_model(weights), image)[0].permute(1, 2, 0)
    pixels = (restored * 255).round().byte().numpy()
    if not cv2.imwrite(str(destination), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot write {destination}")


def main():
    torch.set_num_threads(CPU_THREADS)
    if MODE == "evaluate":
        benchmark(WEIGHTS, RESULTS)
    elif MODE == "train":
        train(TRAINING_OUTPUT, augment=AUGMENT_TRAINING)
    elif MODE == "enhance":
        enhance(WEIGHTS, INPUT_IMAGE, OUTPUT_IMAGE)
    else:
        raise ValueError(f"Unknown MODE {MODE}. Choose evaluate, train or enhance.")


if __name__ == "__main__":
    main()
