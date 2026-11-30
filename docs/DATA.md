# Data preparation

Training reads **local** [Megatron-Energon](https://github.com/NVIDIA/Megatron-Energon)
WebDatasets. Images are read from the local filesystem (or from inside the
dataset shards); no object storage or network access is involved. Remote
references such as `http://`, `s3://` or `bos://` are rejected - download the
images first.

The pipeline has three layers:

```
JSONL + image files
   └─ tools/build_energon_dataset.py ─▶ Energon dataset directory (tar shards + .nv-meta)
         └─ Metadataset YAML (recipe/transfusion/probs/*.yaml) ─▶ one data stream
               └─ transfusion.data_streams / batch_schedule in the training config
```

## 1. Write a JSONL file

One JSON object per line. Image paths may be absolute or relative to an image
root folder.

**Text-to-image** (`--task-type generation`)

```json
{"image": "cats/001.jpg", "caption": "a cat on a sofa"}
{"image": "cats/002.jpg", "captions": ["short caption", "a much longer caption"]}
```

With `captions`, all captions are stored in one sample and one of them is
drawn at random every time the sample is used.

**Image editing** (`--task-type editing`)

```json
{"source_images": ["in.jpg"], "instruction": "make it night", "target_image": "out.jpg"}
```

**Image understanding** (`--task-type understanding`)

The question is part of the data; the code does not add any prompt of its own.

```json
{"images": ["doc.png"],
 "conversations": [{"role": "user", "content": "<image>\nWhat is this?"},
                   {"role": "assistant", "content": "An invoice."}]}
```

The number of `<image>` placeholders must equal the number of images.

**Explicit fragments** (any task type; required for `interleaved`, `text`, `message`)

```json
{"task_type": "understanding", "images": ["a.jpg"],
 "text": ["<image>", "Describe the image.", "A dog."], "mask": [0, 0, 1]}
```

`text` is a list of fragments; the fragment `"<image>"` stands for the next
image in `images`. `mask` has one entry per fragment: `1` = produced by the
model (assistant text, generated image - contributes to the loss), `0` = given
context (user text, input image).

Optional field for every form: `id` (sample key, must be unique).

## 2. Build the dataset

```bash
python tools/build_energon_dataset.py \
    --input annotations.jsonl \
    --image-root /data/my_images \
    --task-type generation \
    --output-dir datasets/my_t2i
```

Records that cannot be converted (missing image, malformed JSON, placeholder
count mismatch, remote URL) are skipped; the first `--max-errors` of them are
reported in detail and the totals are printed at the end.

How images are stored is your choice:

| Option | Stored in the shard | When to use |
| --- | --- | --- |
| default | image paths exactly as written in the JSONL | large datasets; images stay where they are. Relative paths are resolved at training time (see below), so the image folder can be moved |
| `--absolute-paths` | absolute paths | images never move |
| `--embed-images` | the encoded image files themselves | self-contained, portable datasets |

Other options: `--samples-per-shard` (default 10000), `--verify-images` (decode
every image while building), `--skip-image-check` (do not test that files exist).

The output directory looks like this and is used as-is:

```
datasets/my_t2i/
├── shard_000000.tar
├── shard_000000.tar.idx
└── .nv-meta/
```

### Where relative image paths are resolved

For a relative path stored in a dataset, the first match wins:

1. `subflavors.image_root` of the dataset entry in the Metadataset YAML;
2. the `CHEERS_IMAGE_ROOT` environment variable;
3. the working directory of the training process.

## 3. Describe a data stream

A data stream is a Metadataset YAML mixing one or more datasets:

```yaml
__module__: megatron.energon
__class__: MetadatasetV2
splits:
  train:
    blend:
      - weight: 0.7                      # sampling ratio
        path: /data/datasets/my_t2i
        subflavors:
          image_root: /data/my_images    # for relative image paths
      - weight: 0.3
        path: /data/datasets/another_t2i     # absolute paths / embedded images: no image_root
  val:
    path: /data/datasets/my_t2i
    subflavors:
      image_root: /data/my_images
```

Templates: `recipe/transfusion/probs/*.example.yaml`. Energon resolves a
relative `path` against the **directory of the YAML file**, not the working
directory; absolute paths are recommended.

## 4. Reference the streams in the training config

```yaml
transfusion:
  batch_schedule:          # micro-batches drawn from each stream per round
    generation: 384
    understanding: 128
  data_streams:
    generation: recipe/transfusion/probs/generation.yaml
    understanding: recipe/transfusion/probs/understanding.yaml
```

Stream names: `generation`, `understanding`, `text`, `editing`, `interleaved`,
and the on-the-fly image-to-image stream `masked_i2i`, which
must point to **text-to-image** data (`task_type: generation`).

## 5. Check before training

```bash
python tools/check_dataset.py \
    --data-config recipe/transfusion/probs/generation.yaml \
    --stream generation \
    --hf-path ./pretrained/Qwen3-VL-4B-Instruct
```

This runs a few batches through the same tokenization / packing code as
training, on the CPU. Samples whose images cannot be read are skipped with a
warning. If *every* sample is unusable the loader keeps cycling without
producing a batch, so a check that prints nothing for a long time usually
means a wrong `image_root` or a stream/task-type mismatch.

## Sample format reference

Each sample in a shard is a group of tar members sharing a key:

| Member | Content |
| --- | --- |
| `<key>.task_type` | task name as UTF-8 text: `generation`, `editing`, `understanding`, `interleaved`, `text`, `message`, `sft_text`, `sft_image_und` |
| `<key>.json` | `{"text": [...], "mask": [...]}`, or the raw message object for the `sft_*` tasks |
| `<key>.jpgs` | JSON list of image paths (omitted for text-only samples) |
| `<key>.img0`, `<key>.img1`, ... | encoded images, used instead of `jpgs` with `--embed-images` |

Datasets produced by older tooling that stored `task_type` / `jpgs` as Python
pickles are still readable; unpickling is restricted to plain containers,
strings and NumPy arrays.

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHEERS_IMAGE_ROOT` | unset | fallback root for relative image paths |
| `CHEERS_IMAGE_READ_MAX_ATTEMPTS` | `2` | read attempts per image (helps on network filesystems) |
| `CHEERS_MAX_SOURCE_IMAGE_PIXELS` | `67108864` (64 MP) | images with more pixels are skipped |
