# Keypoint extraction from videos

`sapiens/pose/tools/extract_video_keypoints.py` extracts the 308 Sapiens2 keypoints of the
main person from one video or from a directory of videos. It writes one file per video,
`{output_dir}/{video_id}.{ext}`, with exactly one row per decoded frame.

Requires PyAV (`pip install av`) in addition to the repository dependencies.

```bash
export SAPIENS_CHECKPOINT_ROOT=/path/to/sapiens2_models   # contains pose/ and detector/

# One video
python sapiens/pose/tools/extract_video_keypoints.py \
    --input /data/video.mp4 --output-dir /out --model 1b --output-format npz

# A directory, split in 8 jobs (one GPU each); --shard-id goes from 0 to 7
python sapiens/pose/tools/extract_video_keypoints.py \
    --input /data/videos --output-dir /out --model 1b --optimized \
    --num-shards 8 --shard-id 0
```

Run with `--help` for all options. Useful ones:

| Option | Effect |
|---|---|
| `--model {0.4b,0.8b,1b,5b}` | checkpoint size (default `1b`) |
| `--output-format {npz,json,npy}` | default `npz` |
| `--no-flip-test` | skips the mirrored pass: about 2x faster pose, slightly less precise |
| `--det-interval N` | detects the person every N frames; changes the crops and so the keypoints |
| `--no-save-bbox` | omits the person box (it is computed either way) |
| `--recursive` | also searches subdirectories |
| `--overwrite` | redoes existing outputs; by default they are skipped, so jobs can be resumed |

### Speed options

All off by default: everything runs in fp32, as in `tools/vis/vis_pose.py`, which is very
slow (`1b`: 1.3 frames/s on an H100, against 11.4 with `--optimized`). `--optimized` turns
them all on and sets `--batch-size 8`; any of them can be excluded, e.g.
`--optimized --no-detector-fp16`.

| Option | Effect |
|---|---|
| `--bf16` | backbone in bf16, as in training: about 6x faster |
| `--bf16-weights` | backbone weights stored in bf16 (needs `--bf16`): less memory, same result |
| `--compile` | `torch.compile` on the backbone: up to a minute to start, then about 1.4x faster |
| `--fixed-rope` | precomputes the patch positions; removes a small shift added by `--compile` |
| `--head-fp16` | heatmap head in fp16 |
| `--detector-fp16` | encoder of the person detector in fp16: detection 2x faster |

With `1b`, `--optimized` moves the hand keypoints by a median of 0.08 px (640x480 videos)
with respect to the default. The options used are stored in
`meta["optimizations"]`; use the same ones for all the videos of a dataset.

Two videos with the same name stop the run before anything is written: process each folder
(e.g. each Sem-Lex split) with its own `--output-dir`. An existing `npz`/`json` that came from
another video or checkpoint is reported as an error; `npy` has no metadata to check this.
Outputs left empty or truncated by a machine crash are detected and extracted again.

## Formats

`T` frames, image height `H` and width `W` (rotation applied). Rows without a person are zeros.

| | json | npz | npy `[T, 928]` float32 |
|---|---|---|---|
| Coordinates | pixels | `keypoints` `[T,308,2]` int32, pixels x 10 | columns `4+3k`, `5+3k`: x/W, y/H |
| Scores | raw | `scores` `[T,308]` uint8, x 100 (max 2.55) | column `6+3k`, raw |
| `keep` (score >= `--kpt-thr`) | yes | `keep` `[T,308]` uint8 | no |
| `bbox` (x1, y1, x2, y2) | pixels | `bbox` `[T,4]` float32, pixels | no |
| Metadata | top-level keys | `json.loads(str(z["meta"]))` | columns 0-3: frame, fps, W, H |

```python
z = np.load("video.npz", allow_pickle=False)
xy, scores, meta = z["keypoints"] / 10, z["scores"] / 100, json.loads(str(z["meta"]))
```

Keypoint order: [`keypoints308.py`](../sapiens/pose/configs/_base_/keypoints308.py).

## FPS

Frames are never resampled, so poses keep the native FPS. `meta["fps_source"]` says where the
value came from: `avg_frame_rate` (header), `timestamps` (header missing or outside 1-240), or
`dataset_mode` (no valid timestamps either: most frequent FPS in the input directory).

## Known limitation

When only one hand is visible, the model often places the keypoints of both hands on it, with
scores above 0.5. `keep` does not detect this; compare the two hands' positions and scores.
