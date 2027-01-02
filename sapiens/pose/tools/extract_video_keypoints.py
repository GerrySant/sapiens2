# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract Sapiens2 308-keypoint poses from one video or a directory of videos.

One file per video is written to ``{output_dir}/{video_id}.{ext}``, with
exactly one row per decoded frame. See docs/POSE_VIDEO.md for the output formats.
"""

import argparse
import json
import math
import os
import queue
import random
import sys
import threading
import time
import traceback
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
from sapiens.pose.evaluators import nms
from sapiens.pose.models import init_model
from transformers import DetrForObjectDetection, DetrImageProcessor

POSE_ROOT = Path(__file__).resolve().parents[1]
MODELS = ("0.4b", "0.8b", "1b", "5b")
NUM_KEYPOINTS = 308
FORMAT_VERSION = 1
# Speed options. All off by default, as in tools/vis/vis_pose.py (everything in fp32);
# --optimized turns them all on.
OPTIMIZATIONS = (
    "bf16",
    "bf16_weights",
    "compile",
    "fixed_rope",
    "head_fp16",
    "detector_fp16",
)
PERSON_LABEL = 1  # COCO "person" in DETR
MIN_FPS, MAX_FPS = 1.0, 240.0  # anything outside is a bogus header (e.g. 1000)
TRACK_IOU = 0.3
PERSON_SELECTION = (
    "single track: seeded at the detection with the largest area*score in the video, "
    f"followed in both directions by highest IoU (>={TRACK_IOU}), "
    "falling back to largest area*score"
)
VIDEO_EXTS = {
    ".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v", ".mpg", ".mpeg", ".ts",
    ".mts", ".m2ts", ".flv", ".wmv", ".3gp", ".ogv",
}  # fmt: skip


# ------------------------------------------------------------------------------
# Video reading
# ------------------------------------------------------------------------------
def valid_fps(fps):
    return fps is not None and math.isfinite(fps) and MIN_FPS <= fps <= MAX_FPS


def header_fps(stream):
    """avg_frame_rate from the container, or None. r_frame_rate is never used."""
    fps = float(stream.average_rate) if stream.average_rate else None
    return fps if valid_fps(fps) else None


def timestamps_fps(times):
    """(n - 1) / (last - first) over the frame timestamps, or None."""
    if len(times) < 2 or any(t is None for t in times):
        return None
    span = max(times) - min(times)
    fps = (len(times) - 1) / span if span > 0 else None
    return fps if valid_fps(fps) else None


def rotate_frame(img, rotation):
    """Apply the container display rotation (degrees, counterclockwise)."""
    k = round(rotation / 90) % 4
    return np.ascontiguousarray(np.rot90(img, k)) if k else img


class VideoReader:
    """Decodes every frame of a video, in order, as BGR with rotation applied.

    The container is identified by content (libav probing), not by extension. Frames
    are never resampled, duplicated or dropped.
    """

    def __init__(self, path):
        self.path = str(path)
        self.header_fps = None
        self.times = []
        self.size = None  # (H, W) of the first frame
        self.warnings = Counter()

    def __iter__(self):
        self.times, self.size, self.warnings = [], None, Counter()
        with av.open(self.path) as container:
            if not container.streams.video:
                raise ValueError("no video stream")
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            self.header_fps = header_fps(stream)
            packets = container.demux(stream)
            while True:
                try:
                    packet = next(packets)
                except StopIteration:
                    return
                except av.error.InvalidDataError:
                    self.warnings["container damaged: stopped reading early"] += 1
                    return
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:
                    self.warnings["undecodable packet"] += 1
                    continue
                for frame in frames:
                    img = rotate_frame(frame.to_ndarray(format="bgr24"), frame.rotation)
                    if self.size is None:
                        self.size = img.shape[:2]
                    elif img.shape[:2] != self.size:
                        # Browser recordings can change resolution midway: keep a
                        # single pixel space, that of the first frame.
                        self.warnings["frame resized to the first frame size"] += 1
                        img = cv2.resize(img, self.size[::-1])
                    self.times.append(frame.time)
                    yield img


def probe_fps(path):
    """FPS from the header or, failing that, packet timestamps (no decoding)."""
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            fps = header_fps(stream)
            if fps is None:
                times = [
                    float(p.pts * p.time_base)
                    for p in container.demux(stream)
                    if p.pts is not None
                ]
                fps = timestamps_fps(times)
            return fps
    except (av.error.FFmpegError, IndexError, OSError):
        return None


class DatasetFps:
    """Most frequent FPS of the dataset; computed lazily, only if ever needed."""

    def __init__(self, videos, max_videos=2000):
        self.videos, self.max_videos, self.value = videos, max_videos, None

    def get(self):
        if self.value is None:
            videos = self.videos
            if len(videos) > self.max_videos:
                videos = random.Random(0).sample(videos, self.max_videos)
            with ThreadPoolExecutor(8) as pool:
                known = [f for f in pool.map(probe_fps, videos) if f is not None]
            if not known:
                raise ValueError("no FPS in header, timestamps or the whole dataset")
            mode = Counter(round(f, 2) for f in known).most_common(1)[0][0]
            self.value = Counter(f for f in known if round(f, 2) == mode).most_common(
                1
            )[0][0]
            print(f"[fps] dataset mode {self.value:.4f} from {len(known)} videos")
        return self.value


def resolve_fps(reader, dataset_fps):
    """Native FPS of a fully decoded video, and where it came from."""
    from_times = timestamps_fps(reader.times)
    if reader.header_fps is not None:
        if from_times and abs(from_times / reader.header_fps - 1) > 0.05:
            reader.warnings[
                f"header fps {reader.header_fps:.3f} but timestamps give {from_times:.3f}"
            ] += 1
        return reader.header_fps, "avg_frame_rate"
    if from_times is not None:
        return from_times, "timestamps"
    return dataset_fps.get(), "dataset_mode"


# ------------------------------------------------------------------------------
# Input / output files
# ------------------------------------------------------------------------------
def looks_like_video(path):
    """Magic-byte check, for files whose extension is not a known video one."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return False
    return (
        head[4:8] == b"ftyp"
        or head[:4] == b"\x1aE\xdf\xa3"  # Matroska / WebM
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
    )


def list_videos(directory, recursive=False):
    entries = Path(directory).rglob("*") if recursive else Path(directory).iterdir()
    return sorted(
        p
        for p in entries
        if not p.name.startswith(".")
        and (p.suffix.lower() in VIDEO_EXTS or looks_like_video(p))
        and p.is_file()
    )


def find_collisions(videos):
    by_id = {}
    for path in videos:
        by_id.setdefault(path.stem, []).append(path)
    return {k: v for k, v in by_id.items() if len(v) > 1}


def output_path(out_dir, video_id, fmt):
    return Path(out_dir) / f"{video_id}.{fmt}"


def read_meta(path):
    """Metadata of an existing output; None for npy, which has no metadata."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    if path.suffix == ".json":  # "frames" is always the last key: read only the head
        with open(path) as f:
            head = f.read(16384)
        return json.loads(head[: head.index(', "frames": [')] + "}")
    return None


def is_damaged(path):
    """True for an output of this tool that a machine crash left unusable.

    That is: empty, filled with zeros or truncated. Files that were not written by this
    tool are never reported as damaged, so that they are not overwritten.
    """
    with open(path, "rb") as f:
        head = f.read(16384)
        f.seek(max(f.seek(0, os.SEEK_END) - 2, 0))
        tail = f.read()
    if not head.strip(b"\0"):
        return True
    suffix = Path(path).suffix
    if suffix == ".npz":  # the zip index is at the end of the file
        return head.startswith(b"PK") and not zipfile.is_zipfile(path)
    if suffix == ".json":
        return b', "frames": [' in head and tail != b"]}"
    if suffix == ".npy" and head.startswith(b"\x93NUMPY"):
        try:  # mmap checks the file size against the header
            rows = np.load(path, mmap_mode="r")
        except (ValueError, EOFError):
            return True
        # Column 1 is the fps, which is never 0
        return rows.ndim == 2 and len(rows) > 0 and not rows[-1, 1:2].any()
    return False


def save_keypoints(out_dir, video_id, fmt, xy, scores, keep, meta, bbox=None):
    """xy [T,308,2] px, scores [T,308], keep [T,308] 0/1, bbox [T,4] px or None."""
    T = xy.shape[0]
    assert T == meta["num_frames"] and xy.shape == (T, NUM_KEYPOINTS, 2)
    assert scores.shape == keep.shape == (T, NUM_KEYPOINTS)
    assert np.isfinite(xy).all() and np.isfinite(scores).all()
    assert bbox is None or (bbox.shape == (T, 4) and np.isfinite(bbox).all())

    H, W = meta["image_size"]
    kp_scale, score_scale = (10, 100) if fmt == "npz" else (1, 1)
    encoding = {
        "keypoints": {"unit": "pixel", "scale": kp_scale},
        "scores": {"scale": score_scale},
    }
    if bbox is not None:
        encoding["bbox"] = {"unit": "pixel", "scale": 1}
    meta = {**meta, "encoding": encoding}

    path = output_path(out_dir, video_id, fmt)
    tmp = path.with_name(f".{video_id}.{os.getpid()}.tmp.{fmt}")
    try:
        if fmt == "json":
            frames = []
            for t in range(T):
                frame = {
                    "frame": t,
                    "keypoints": xy[t].tolist(),
                    "scores": scores[t].tolist(),
                    "keep": keep[t].astype(int).tolist(),
                }
                if bbox is not None:
                    frame["bbox"] = bbox[t].tolist()
                frames.append(frame)
            with open(tmp, "w") as f:
                f.write(json.dumps({**meta, "frames": frames}, allow_nan=False))
        elif fmt == "npz":
            extra = {} if bbox is None else {"bbox": bbox.astype(np.float32)}
            np.savez_compressed(
                tmp,
                keypoints=np.round(xy * kp_scale).astype(np.int32),
                scores=np.clip(np.round(scores * score_scale), 0, 255).astype(np.uint8),
                keep=keep.astype(np.uint8),
                meta=np.array(json.dumps(meta)),
                **extra,
            )
        elif fmt == "npy":
            out = np.empty((T, 4 + 3 * NUM_KEYPOINTS), dtype=np.float32)
            out[:, 0] = np.arange(T)
            out[:, 1:4] = [meta["fps"], W, H]
            out[:, 4::3] = xy[..., 0] / W
            out[:, 5::3] = xy[..., 1] / H
            out[:, 6::3] = scores
            np.save(tmp, out)
        else:
            raise ValueError(f"unsupported format: {fmt}")
        # Never leave a half-written output, not even if the machine crashes: without
        # fsync, the rename can reach the disk before the data.
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


# ------------------------------------------------------------------------------
# Person detection and selection
# ------------------------------------------------------------------------------
class PersonDetector:
    """Batched version of the DETR person detector used by tools/vis/vis_pose.py."""

    def __init__(self, ckpt_dir, device, bbox_thr=0.3, nms_thr=0.3, fp16=False):
        self.proc = DetrImageProcessor.from_pretrained(ckpt_dir)
        self.model = DetrForObjectDetection.from_pretrained(ckpt_dir).eval().to(device)
        self.device, self.bbox_thr, self.nms_thr = device, bbox_thr, nms_thr
        if fp16:
            # Half of the time goes to the encoder in fp32. With only this part in
            # fp16 the boxes move < 0.5 px; with the whole model, up to 2 px.
            self.model.to(memory_format=torch.channels_last)
            encoder = self.model.model.encoder
            encoder.forward = torch.autocast("cuda", torch.float16)(encoder.forward)

    @torch.inference_mode()
    def __call__(self, frames):
        """Same-size BGR frames -> list of [N, 5] arrays (x1, y1, x2, y2, score)."""
        batch = torch.from_numpy(np.stack(frames)).to(self.device)
        batch = batch.permute(0, 3, 1, 2).flip(1)  # BGR HWC -> RGB CHW
        inputs = self.proc(images=list(batch), return_tensors="pt").to(self.device)
        results = self.proc.post_process_object_detection(
            self.model(**inputs),
            target_sizes=[frames[0].shape[:2]] * len(frames),
            threshold=self.bbox_thr,
        )
        dets = []
        for r in results:
            person = r["labels"] == PERSON_LABEL
            det = torch.cat([r["boxes"][person], r["scores"][person, None]], dim=1)
            det = det.float().cpu().numpy()
            dets.append(det[nms(det, self.nms_thr)] if len(det) else det)
        return dets


def box_iou(box, boxes):
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:4], boxes[:, 2:4])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
    area = np.prod(boxes[:, 2:4] - boxes[:, :2], axis=1)
    return inter / (np.prod(box[2:4] - box[:2]) + area - inter + 1e-9)


def select_person(dets):
    """Pick the same main person in all frames (see PERSON_SELECTION).

    Returns [T, 4] boxes, all zeros where nobody was detected.
    """
    boxes = np.zeros((len(dets), 4), dtype=np.float32)
    weights = [np.prod(d[:, 2:4] - d[:, :2], axis=1) * d[:, 4] for d in dets]
    peaks = [w.max() if len(w) else -1.0 for w in weights]
    if not peaks or max(peaks) < 0:
        return boxes
    seed = int(np.argmax(peaks))
    for order in (range(seed, len(dets)), range(seed, -1, -1)):
        last = None
        for t in order:
            if not len(dets[t]):
                continue
            i = int(np.argmax(weights[t]))
            if last is not None:
                iou = box_iou(last, dets[t])
                if iou.max() >= TRACK_IOU:
                    i = int(np.argmax(iou))
            last = boxes[t] = dets[t][i, :4]
    return boxes


# ------------------------------------------------------------------------------
# Pose
# ------------------------------------------------------------------------------
def decode_udp_heatmaps(heatmaps, codec):
    """GPU batch version of ``UDPHeatmap.decode`` that also rejects runaway refinements.

    [B, K, H, W] -> keypoints [B, K, 2] in input-crop pixels, scores [B, K].
    """
    B, K, H, W = heatmaps.shape
    hm = heatmaps.float().reshape(B * K, 1, H, W)
    scores, index = hm.flatten(1).max(dim=1)
    x, y = index % W, index // W

    # Gaussian blur, rescaled to keep the original maximum, then log
    k = codec.blur_kernel_size
    g = torch.from_numpy(cv2.getGaussianKernel(k, 0, cv2.CV_32F)).to(hm)
    blur = F.conv2d(hm, g.view(1, 1, k, 1), padding=(k // 2, 0))
    blur = F.conv2d(blur, g.view(1, 1, 1, k), padding=(0, k // 2))
    blur *= (scores / blur.flatten(1).amax(dim=1)).view(-1, 1, 1, 1)
    logs = F.pad(blur.clamp_(1e-3, 50.0).log_(), (1, 1, 1, 1), mode="replicate")
    logs = logs.flatten(1).double()

    # Second-order (DARK) refinement around the maximum
    stride = W + 2
    center = (x + 1) + (y + 1) * stride

    def at(dx, dy):
        return logs.gather(1, (center + dx + dy * stride)[:, None])[:, 0]

    c, r, l, d, u = at(0, 0), at(1, 0), at(-1, 0), at(0, 1), at(0, -1)
    gx, gy = 0.5 * (r - l), 0.5 * (d - u)
    eps = float(np.finfo(np.float32).eps)
    hxx, hyy = r - 2 * c + l + eps, d - 2 * c + u + eps
    hxy = 0.5 * (at(1, 1) - r - d + 2 * c - l - u + at(-1, -1))
    det = hxx * hyy - hxy * hxy
    dx = (hyy * gx - hxy * gy) / det
    dy = (hxx * gy - hxy * gx) / det
    # On flat or irregular heatmaps this Newton step can jump hundreds of pixels. A
    # step longer than the target gaussian's sigma is meaningless (as is NaN, which
    # also compares False): keep the heatmap maximum instead.
    ok = torch.hypot(dx, dy) <= codec.sigma
    kpts = torch.stack([x - torch.where(ok, dx, 0), y - torch.where(ok, dy, 0)], dim=1)

    size = torch.tensor([W - 1, H - 1], device=kpts.device)
    kpts = kpts / size * torch.tensor(codec.input_size, device=kpts.device)
    return kpts.view(B, K, 2), scores.view(B, K)


class FixedRope(torch.nn.Module):
    """Rotary position embedding of the patch grid, precomputed for the input size.

    It does not depend on the image. Its values are rounded to bf16 step by step;
    torch.compile fuses those steps and rounds differently from training, which
    shifts the keypoints slightly (about 0.1 px).
    """

    def __init__(self, sincos):
        super().__init__()
        self.sincos = sincos

    def forward(self, *, H, W):
        assert self.sincos[0].shape[0] == H * W
        return self.sincos


class PoseEstimator:
    def __init__(
        self,
        config,
        checkpoint,
        device,
        flip_test=None,
        bf16=False,
        compile_size=0,
        fixed_rope=False,
        head_fp16=False,
        bf16_weights=False,
    ):
        self.model = init_model(str(config), str(checkpoint), device=device)
        cfg = self.model.cfg
        assert cfg.num_keypoints == NUM_KEYPOINTS
        metainfo = parse_pose_metainfo(
            dict(from_file=str(POSE_ROOT / "configs/_base_/keypoints308.py"))
        )
        self.flip_indices = torch.as_tensor(metainfo["flip_indices"], device=device)
        codec = dict(cfg.codec)
        assert codec.pop("type") == "UDPHeatmap"
        self.codec = UDPHeatmap(**codec)
        self.padding = next(
            t.padding for t in self.model.pipeline.transforms if hasattr(t, "padding")
        )
        self.model.data_preprocessor.to(device)
        self.device, self.bf16, self.head_fp16 = device, bf16, head_fp16
        backbone = self.model.backbone
        if fixed_rope:
            W, H = (size // backbone.patch_size for size in self.codec.input_size)
            with torch.no_grad():
                backbone.rope_embed = FixedRope(backbone.rope_embed(H=H, W=W))
        if bf16_weights:  # same result as autocast, without casting on every batch
            for module in backbone.modules():
                if isinstance(module, torch.nn.Linear):
                    module.to(torch.bfloat16)
        if head_fp16:
            self.model.decode_head.to(memory_format=torch.channels_last)
        self.compile_size = compile_size  # fixed batch size when compiling, else 0
        if compile_size:
            backbone.compile()
        self.flip_test = cfg.val_cfg["flip_test"] if flip_test is None else flip_test

    def crop(self, frame, box):
        """Runs on CPU workers: person crop at the model input size."""
        data = self.model.pipeline(
            dict(img=frame, bbox=box[None], bbox_score=np.ones(1, dtype=np.float32))
        )
        meta = data["data_samples"]["meta"]
        center = np.asarray(meta["bbox_center"], dtype=np.float64).reshape(2)
        scale = np.asarray(meta["bbox_scale"], dtype=np.float64).reshape(2)
        return data["inputs"], center, scale

    def _heatmaps(self, x):
        # The head never runs in bf16: too coarse for sub-pixel decoding
        with torch.autocast("cuda", torch.bfloat16, enabled=self.bf16):
            feats = self.model.backbone(x)[0]
        feats = feats.float()
        if self.head_fp16:
            feats = feats.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.float16, enabled=self.head_fp16):
            return self.model.decode_head(feats).float()

    @torch.inference_mode()
    def __call__(self, crops):
        n = len(crops)
        crops = crops + crops[-1:] * (self.compile_size - n)
        inputs, centers, scales = zip(*crops)
        x = torch.stack(inputs).to(self.device, non_blocking=True)
        x = self.model.data_preprocessor(dict(inputs=x))["inputs"]
        heatmaps = self._heatmaps(x)
        if self.flip_test:
            flipped = self._heatmaps(x.flip(-1)).flip(-1)[:, self.flip_indices]
            heatmaps = (heatmaps + flipped) / 2.0
        kpts, scores = decode_udp_heatmaps(heatmaps, self.codec)
        kpts, scores = kpts.cpu().numpy(), scores.cpu().numpy()
        # Undo the crop: back to full-frame pixels
        centers, scales = np.stack(centers)[:, None], np.stack(scales)[:, None]
        kpts = kpts / self.codec.input_size * scales + centers - 0.5 * scales
        return kpts[:n], scores[:n]


# ------------------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------------------
def prefetch(iterable, size):
    """Run an iterable in a background thread, keeping `size` items ready."""
    q, stop, end = queue.Queue(size), threading.Event(), object()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            for item in iterable:
                if not put((item, None)):
                    return
            put((end, None))
        except BaseException as e:
            put((end, e))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while True:
            item, error = q.get()
            if error is not None:
                raise error
            if item is end:
                return
            yield item
    finally:
        stop.set()
        thread.join()


def batched(iterable, n):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def detect_video(reader, detector, det_interval, batch_size):
    """First pass: person boxes [T, 4] for every decoded frame."""
    keyframes = (f for t, f in enumerate(reader) if t % det_interval == 0)
    dets = []
    for frames in prefetch(batched(keyframes, batch_size), 2):
        dets.extend(detector(frames))
    T = len(reader.times)
    if T == 0:
        raise ValueError("no decodable frames")
    # Between keyframes, repeat the last known box
    return np.repeat(select_person(dets), det_interval, axis=0)[:T]


def pose_video(reader, boxes, pose, pool, batch_size):
    """Second pass: keypoints in full-frame pixels; zeros where there is no person."""
    T = len(boxes)
    xy = np.zeros((T, NUM_KEYPOINTS, 2), dtype=np.float32)
    scores = np.zeros((T, NUM_KEYPOINTS), dtype=np.float32)
    has_person = boxes.any(axis=1)

    def crop_batches():
        frames = ((t, f) for t, f in enumerate(reader) if has_person[t])
        for batch in batched(frames, batch_size):
            crops = pool.map(lambda tf: pose.crop(tf[1], boxes[tf[0]]), batch)
            yield [t for t, _ in batch], list(crops)

    for index, crops in prefetch(crop_batches(), 2):
        xy[index], scores[index] = pose(crops)
    if len(reader.times) != T:
        raise RuntimeError(f"decoded {len(reader.times)} frames, expected {T}")
    return xy, scores


def process_video(path, args, detector, pose, pool, dataset_fps):
    reader = VideoReader(path)
    boxes = detect_video(reader, detector, args.det_interval, args.det_batch_size)
    xy, scores = pose_video(reader, boxes, pose, pool, args.batch_size)
    fps, fps_source = resolve_fps(reader, dataset_fps)
    meta = {
        "video": path.stem,
        "image_size": [int(v) for v in reader.size],
        "fps": fps,
        "num_frames": len(xy),
        "num_keypoints": NUM_KEYPOINTS,
        "model": f"sapiens2_{args.model}",
        "checkpoint": args.checkpoint.name,
        "kpt_thr": args.kpt_thr,
        "filters": {},
        "person_selection": PERSON_SELECTION,
        "bbox_source": args.detector.name if args.save_bbox else None,
        "format_version": FORMAT_VERSION,
        "fps_source": fps_source,
        "flip_test": bool(pose.flip_test),
        "optimizations": [name for name in OPTIMIZATIONS if getattr(args, name)],
        "det_interval": args.det_interval,
        "source_path": str(path),
    }
    if args.save_bbox:
        W, H = pose.codec.input_size
        meta["bbox_interval"] = args.det_interval
        meta["bbox_padding"] = {"scale": pose.padding, "aspect_ratio_w_h": W / H}
    save_keypoints(
        args.output_dir,
        path.stem,
        args.output_format,
        xy,
        scores,
        (scores >= args.kpt_thr).astype(np.uint8),
        meta,
        boxes if args.save_bbox else None,
    )
    return meta, int((~boxes.any(axis=1)).sum()), reader.warnings


def check_existing(path, video, args):
    """True if `path` is this video's finished output; error if it is another's."""
    if not path.exists() or args.overwrite:
        return False
    if is_damaged(path):
        print(f"  WARNING {video.name}: damaged output, extracting it again", flush=True)
        return False
    meta = read_meta(path)
    if meta is not None:
        for key, expected in (
            ("source_path", str(video)),
            ("checkpoint", args.checkpoint.name),
        ):
            if meta.get(key) != expected:
                raise FileExistsError(
                    f"{path} already exists with {key}={meta.get(key)}; not overwriting"
                )
    return True


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--input", required=True, type=Path, help="video file or directory")
    p.add_argument("--output-dir", required=True, type=Path, help="created if missing")
    p.add_argument("--model", choices=MODELS, default="1b", help="Sapiens2 size")
    p.add_argument("--output-format", choices=("json", "npz", "npy"), default="npz")
    p.add_argument("--recursive", action="store_true", help="search subdirectories")
    p.add_argument("--overwrite", action="store_true", help="redo existing outputs")
    p.add_argument(
        "--checkpoint-root",
        type=Path,
        default=os.environ.get("SAPIENS_CHECKPOINT_ROOT", "~/sapiens2_host"),
        help="directory with pose/ and detector/",
    )
    p.add_argument("--checkpoint", type=Path, help="override the pose checkpoint file")
    p.add_argument("--detector", type=Path, help="override the DETR directory")
    p.add_argument("--kpt-thr", type=float, default=0.5, help="threshold for `keep`")
    p.add_argument("--bbox-thr", type=float, default=0.3, help="person score threshold")
    p.add_argument("--nms-thr", type=float, default=0.3, help="person NMS IoU")
    p.add_argument(
        "--save-bbox",
        action=argparse.BooleanOptionalAction,
        help="store the person box (default: yes; it is computed anyway)",
    )
    p.add_argument(
        "--det-interval",
        type=int,
        default=1,
        help="detect every N frames; N>1 is faster but changes crops and keypoints",
    )
    p.add_argument(
        "--flip-test",
        action=argparse.BooleanOptionalAction,
        help="average with the mirrored image (default: as in the model config)",
    )
    p.add_argument(
        "--optimized",
        action="store_true",
        help="turn on all the options of the 'optimizations' group; one can still be "
        "excluded, e.g. --optimized --no-detector-fp16",
    )
    g = p.add_argument_group("optimizations", "faster, off unless --optimized")
    for name, text in (
        ("bf16", "run the backbone in bf16, as in training: about 6x faster"),
        ("bf16-weights", "store its weights in bf16 (needs --bf16): less memory"),
        ("compile", "torch.compile the backbone: slow start, faster on long runs"),
        ("fixed-rope", "precompute the patch positions; makes --compile more exact"),
        ("head-fp16", "run the heatmap head in fp16 instead of fp32"),
        ("detector-fp16", "run the encoder of the person detector in fp16"),
    ):
        g.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, help=text)
    p.add_argument(
        "--batch-size", type=int, help="pose batch size (default: 16; 8 if --optimized)"
    )
    p.add_argument("--det-batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4, help="CPU threads for cropping")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-shards", type=int, default=1, help="split the videos in N")
    p.add_argument("--shard-id", type=int, default=0, help="part to process, from 0")
    args = p.parse_args()

    for name in OPTIMIZATIONS:
        if getattr(args, name) is None:
            setattr(args, name, args.optimized)
    if args.batch_size is None:
        args.batch_size = 8 if args.optimized else 16
    if args.bf16_weights and not args.bf16:
        p.error("--bf16-weights needs --bf16")
    if min(args.det_interval, args.batch_size, args.det_batch_size, args.workers) < 1:
        p.error("intervals, batch sizes and workers must be >= 1")
    if not 0 <= args.shard_id < args.num_shards:
        p.error("--shard-id must be in [0, num-shards)")
    if args.output_format == "npy" and args.save_bbox:
        print("WARNING: npy cannot store the bbox; --save-bbox is ignored")
    args.save_bbox = args.output_format != "npy" and args.save_bbox is not False

    root = Path(args.checkpoint_root).expanduser()
    args.checkpoint = (
        args.checkpoint or root / f"pose/sapiens2_{args.model}_pose.safetensors"
    )
    args.detector = args.detector or root / "detector/detr-resnet-101-dc5"
    for path in (args.input, args.checkpoint, args.detector):
        if not path.exists():
            p.error(f"not found: {path}")
    args.input = args.input.absolute()
    return args


def main():
    args = parse_args()

    if args.input.is_dir():
        videos = list_videos(args.input, args.recursive)
        dataset = videos
    else:
        videos = [args.input]
        dataset = None
    if not videos:
        sys.exit(f"ERROR: no videos in {args.input} (use --recursive for subfolders)")
    collisions = find_collisions(videos)
    if collisions:
        for paths in list(collisions.values())[:10]:
            print("  " + "  <->  ".join(map(str, paths)), file=sys.stderr)
        sys.exit(
            f"ERROR: {len(collisions)} video names are repeated and would share an "
            "output file. Process each folder with its own --output-dir."
        )
    videos = videos[args.shard_id :: args.num_shards]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    failed, todo = [], []

    def fail(path, error):
        failed.append(path)
        print(f"ERROR {path}: {type(error).__name__}: {error}", file=sys.stderr)

    for path in videos:
        try:
            out = output_path(args.output_dir, path.stem, args.output_format)
            if not check_existing(out, path, args):
                todo.append(path)
        except Exception as e:
            fail(path, e)
    skipped = len(videos) - len(todo) - len(failed)
    print(f"{len(videos)} videos: {len(todo)} to do, {skipped} already done")

    if todo:
        active = [name for name in OPTIMIZATIONS if getattr(args, name)]
        print(f"optimizations: {', '.join(active) or 'none'}; batch {args.batch_size}")
        config_name = "shutterstock_goliath_3po"
        config = (
            POSE_ROOT
            / f"configs/keypoints308/{config_name}"
            / f"sapiens2_{args.model}_keypoints308_{config_name}-1024x768.py"
        )
        pose = PoseEstimator(
            config,
            args.checkpoint,
            args.device,
            args.flip_test,
            args.bf16,
            args.batch_size if args.compile else 0,
            args.fixed_rope,
            args.head_fp16,
            args.bf16_weights,
        )
        detector = PersonDetector(
            args.detector,
            args.device,
            args.bbox_thr,
            args.nms_thr,
            args.detector_fp16,
        )
        if dataset is None:
            dataset = list_videos(args.input.parent)
        dataset_fps = DatasetFps(dataset)

        start, frames = time.perf_counter(), 0
        with ThreadPoolExecutor(args.workers) as pool:
            for i, path in enumerate(todo, 1):
                t0 = time.perf_counter()
                try:
                    meta, empty, warnings = process_video(
                        path, args, detector, pose, pool, dataset_fps
                    )
                except torch.OutOfMemoryError:
                    raise  # would fail for every video: lower --batch-size
                except Exception as e:
                    fail(path, e)
                    if not isinstance(e, (ValueError, av.error.FFmpegError)):
                        traceback.print_exc()
                    continue
                seconds = time.perf_counter() - t0
                frames += meta["num_frames"]
                print(
                    f"[{i}/{len(todo)}] {path.name}: {meta['num_frames']} frames, "
                    f"{meta['fps']:.3f} fps ({meta['fps_source']}), "
                    f"{empty} without person, {seconds:.1f}s",
                    flush=True,
                )
                for text, n in warnings.items():
                    print(f"  WARNING {path.name}: {text} (x{n})", flush=True)
        seconds = time.perf_counter() - start
        print(
            f"Done: {frames} frames in {seconds:.1f}s ({frames / seconds:.1f} frames/s), "
            f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
        )

    if failed:
        sys.exit(f"{len(failed)} videos failed (see ERROR lines above)")


if __name__ == "__main__":
    main()
