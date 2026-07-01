# Instagram Ad Video Processor

Turns a talking-head video into a polished, 9:16 Instagram ad: transcribes your
speech, blurs the background while keeping you sharp, overlays bold synced
captions, and exports an upload-ready H.264 MP4.

## What it does

1. **Transcribe** — `faster-whisper` extracts word-level timestamps from the audio.
2. **Background blur** — MediaPipe selfie segmentation isolates you frame by frame;
   everything behind you gets Gaussian-blurred (edges feathered so it doesn't look
   like a hard cutout), you stay sharp.
3. **Captions** — Words are grouped into 2-3 word chunks matching your speech
   pacing, rendered bold/all-caps on a semi-transparent box positioned below your
   face (never over it), with a clean sans-serif font (Arial/Helvetica Bold if
   available on your Mac, else a bundled fallback).
4. **Framing** — A face tracker (smoothed to avoid jitter) drives a 9:16 crop so
   you stay centered, resized to exactly 1080x1920.
5. **Export** — Encoded via ffmpeg as H.264 MP4 with a bitrate calculated to land
   around your target file size (default ~25MB) for fast upload.

## Setup (macOS)

```bash
brew install ffmpeg
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

> MediaPipe currently publishes wheels for Python 3.9–3.11. If `pip install` fails
> on a newer Python, install Python 3.11 (e.g. via `brew install python@3.11`) and
> create the venv with that instead.

## Usage

```bash
python instagram_ad_processor.py -i /path/to/your_video.mov -o /path/to/output_folder
```

The output is saved as `<output_folder>/<input_basename>_ig_ad.mp4`.

### What input video to provide

Any common format works (MOV/MP4 from iPhone or a camera, any resolution/aspect
ratio — the script crops to 9:16 automatically). For best results:

- You're the main subject, reasonably well-lit, facing roughly toward the camera.
- Clear audio (minimal background noise) so the transcript is accurate.
- Length matching your intended ad (Instagram feed/reels ads typically run
  15-60s, but any length works).

Give me the path to that file and I can walk through running it, or run it here
if you upload/mount the video into this environment.

### Useful options

| Flag | Default | Description |
|---|---|---|
| `--model-size` | `small` | faster-whisper model (`tiny`/`base`/`small`/`medium`/`large-v3`). Bigger = more accurate, slower. |
| `--chunk-size` | `3` | Max words per caption chunk. |
| `--blur-strength` | `55` | Background Gaussian blur kernel size (odd int; higher = blurrier). |
| `--caption-style` | `dark` | `dark` = black box/white text, `light` = white box/black text. |
| `--font-path` | auto-detect | Path to a bold sans-serif `.ttf`/`.ttc` to force a specific font. |
| `--target-size-mb` | `25` | Target output file size in MB. |

Example with custom tuning:

```bash
python instagram_ad_processor.py \
  -i ~/Movies/pitch_raw.mov \
  -o ~/Desktop/ig_ads \
  --model-size medium \
  --blur-strength 65 \
  --caption-style light \
  --target-size-mb 28
```

The script prints progress through each stage (audio extraction, transcription,
per-frame processing with a progress bar, and final encode), then reports the
output path and file size.

## Notes

- Processing time is dominated by the per-frame face detection + segmentation
  loop; expect roughly real-time-to-a-few-times-real-time on a modern Mac,
  depending on video length/resolution and `--model-size`.
- Original audio is preserved untouched and re-muxed into the final export.
