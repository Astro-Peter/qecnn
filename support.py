import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 480, 320
FRAME_BYTES = WIDTH * HEIGHT * 3 // 2
TRAIN_COUNT, VALIDATION_COUNT = 192, 8


# Original QECNN scores on the 100 test frames, in stream order.
TEST_DECODED_SHA256 = "b6679e6a152be6562f990d57d77c337f5b6b1d74f46562076431ca4ef4481a4b"
TEST_CLEAN_SHA256 = "8ee5b1441b938daf63bf770f268c8b5ecf24879dd9a879b87845509d0c7fb4c8"
QECNN_PSNR = (
    26.52286718130624, 26.117288127880215, 25.345015052417253, 27.00541126106126, 23.626012302711622,
    29.963271644142047, 24.07315205457251, 21.20826306085815, 24.582328514858467, 25.654771816065217,
    23.391210057733733, 23.332166208405507, 26.008496825727203, 26.281747955189466, 22.89299145942655,
    21.675028227314943, 29.998701210553676, 29.272299263244136, 24.19307097385747, 23.991141670141594,
    20.328487851858288, 22.101200797235975, 22.35840289614348, 23.440167567703654, 23.983981779618766,
    25.004824567750802, 24.48283831707824, 25.98395914795595, 29.928141205610558, 18.80733301364581,
    26.019923213966504, 19.23287885347812, 21.704715630040134, 22.946767528935116, 29.939974382794787,
    24.044481600813224, 25.950678249273377, 25.490556177280844, 25.369008065926785, 27.0121915916963,
    24.951413655235797, 23.532786288376805, 25.238548950834975, 24.97642890838963, 22.7404552023171,
    30.77001140523535, 21.23900283918718, 22.259343184307664, 22.99723750954209, 28.658109417426942,
    22.980994223486842, 22.953469082835287, 29.346962091047942, 29.132008367020255, 24.66112929181246,
    22.63952878630471, 19.11257013638417, 24.389397464958833, 28.785464680881475, 27.711136451502654,
    28.476950022992995, 26.77371417035022, 28.506265110273663, 21.88082262170451, 23.135236047889528,
    24.539900919666877, 34.3885518992317, 19.401297465010288, 20.945651043288173, 25.77900202163919,
    27.10635549181069, 22.59087759829031, 24.054075525633664, 23.5233668826015, 22.678026196196353,
    26.98239803179792, 21.500039633565674, 26.300841059777152, 28.63606914732779, 27.653080624811544,
    31.66407043630093, 26.094138506968108, 20.648524194880192, 20.04820130042067, 23.357017938494423,
    22.462746183337508, 24.539283162303324, 26.054008056498127, 23.99364978906375, 22.750832968674906,
    25.981544574723706, 25.359442604791987, 26.732956587761265, 23.061187012596047, 23.86239895215433,
    20.198492792372782, 24.13997008702729, 23.273114579426462, 23.8013292682443, 22.546717938234394,
)


def yuv2rgb(Y, U, V, fw, fh):
    U_new = cv2.resize(U, (fw, fh), interpolation=cv2.INTER_CUBIC)
    V_new = cv2.resize(V, (fw, fh), interpolation=cv2.INTER_CUBIC)
    rf = Y + 1.4075 * (V_new - 128.0)
    gf = Y - 0.3455 * (U_new - 128.0) - 0.7169 * (V_new - 128.0)
    bf = Y + 1.7790 * (U_new - 128.0)
    rf = np.clip(rf, 0, 255)
    gf = np.clip(gf, 0, 255)
    bf = np.clip(bf, 0, 255)
    return rf, gf, bf


def read_frames(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    if data.size % FRAME_BYTES:
        raise ValueError(f"Incomplete 480×320 YUV420 frame in {path}")
    return data.reshape(-1, FRAME_BYTES)


def planes(row):
    pixels = WIDTH * HEIGHT
    y, u, v = np.split(row, [pixels, pixels + pixels // 4])
    return y.reshape(HEIGHT, WIDTH), u.reshape(HEIGHT // 2, WIDTH // 2), v.reshape(HEIGHT // 2, WIDTH // 2)


def rgb(channels):
    height, width = channels[0].shape
    values = np.stack(yuv2rgb(*channels, width, height)).astype(np.float32)
    return torch.from_numpy(values).div_(255)


class FramePairs:
    def __init__(self, *, test=False):
        if test:
            decoded = ROOT / "testcompyuv/BSD500valc.yuv"
            clean = ROOT / "testrawyuv/BSD500val.yuv"
        else:
            decoded = ROOT / "traincompyuv/BSD500trainc.yuv"
            clean = ROOT / "trainrawyuv/BSD500train.yuv"
        self.decoded = read_frames(decoded)
        self.clean = read_frames(clean)
        if self.decoded.shape != self.clean.shape:
            raise ValueError("Compressed and clean streams have different frame counts")

    def __len__(self):
        return len(self.clean)

    def pair(self, index):
        return torch.stack((rgb(planes(self.decoded[index])), rgb(planes(self.clean[index]))))


def view_planes(channels, view):
    if view == 8:
        return channels
    if view >= 4:
        channels = [np.fliplr(plane) for plane in channels]
    return tuple(np.rot90(plane, view % 4) for plane in channels)


class TrainingViews:
    def __init__(self, frames, *, augment=True, mirror=True):
        self.frames = frames
        self.mirror = mirror
        self.augment = augment
        if len(frames) != TRAIN_COUNT + VALIDATION_COUNT:
            raise ValueError("Expected 192 training and 8 validation frames")

    def pair(self, index, view):
        # Repeat the upright pair once to keep the nine training visits per source.
        if not self.augment or view in (0, 8):
            return self.frames.pair(index)
        if not self.mirror:
            view %= 4
        decoded = view_planes(planes(self.frames.decoded[index]), view)
        clean = view_planes(planes(self.frames.clean[index]), view)
        return torch.stack((rgb(decoded), rgb(clean)))

    def batches(self, rng, batch_size, geometries=range(9)):
        batches = []
        for view in geometries:
            order = rng.permutation(TRAIN_COUNT)
            for start in range(0, TRAIN_COUNT, batch_size):
                batches.append((order[start:start + batch_size], view))
        rng.shuffle(batches)
        for indices, view in batches:
            pairs = [self.pair(int(i), view) for i in indices]
            inputs, targets = zip(*pairs, strict=True)
            yield torch.stack(inputs), torch.stack(targets)


def compare_with_reference(report, frames, metric="ensemble_db"):
    if (hashlib.sha256(frames.decoded).hexdigest() != TEST_DECODED_SHA256
            or hashlib.sha256(frames.clean).hexdigest() != TEST_CLEAN_SHA256):
        raise ValueError("The test streams differ from the benchmark reference")
    if [row["frame"] for row in report["frames"]] != list(range(len(QECNN_PSNR))):
        raise ValueError("Expected all benchmark frames in order")
    for row, score in zip(report["frames"], QECNN_PSNR):
        row["qecnn_db"] = score
    mean = float(np.mean(QECNN_PSNR))
    gain = report["mean"][metric] - mean
    report["mean"]["qecnn_db"] = mean
    report.update(gain_over_qecnn_db=gain, target_db=mean + 0.1, success=(gain >= 0.1))
