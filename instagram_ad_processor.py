#!/usr/bin/env python3
"""
Instagram Ad Video Processor
=============================
Turns a talking-head video into a polished 9:16 Instagram ad:
  1. Transcribes speech with faster-whisper (word-level timestamps)
  2. Face-aware crop to 1080x1920, subject kept centered
  3. Background blur (person stays sharp) via MediaPipe selfie segmentation
  4. Bold, all-caps, 2-3 word captions synced to speech, placed below the face
  5. Encodes to H.264 MP4 sized for fast Instagram upload (~20-30MB)

Usage:
    python instagram_ad_processor.py -i /path/to/input.mov -o /path/to/output_dir

Requires the `ffmpeg` / `ffprobe` binaries on PATH (e.g. `brew install ffmpeg` on macOS)
and the Python packages listed in requirements.txt (`pip install -r requirements.txt`).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("Missing dependency 'opencv-python'. Run: pip install -r requirements.txt")

try:
    import mediapipe as mp
except ImportError:
    sys.exit("Missing dependency 'mediapipe'. Run: pip install -r requirements.txt")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Missing dependency 'Pillow'. Run: pip install -r requirements.txt")

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("Missing dependency 'tqdm'. Run: pip install -r requirements.txt")

try:
    from faster_whisper import WhisperModel
except ImportError:
    sys.exit("Missing dependency 'faster-whisper'. Run: pip install -r requirements.txt")


TARGET_W, TARGET_H = 1080, 1920
TARGET_RATIO = TARGET_W / TARGET_H  # 9:16

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir Next.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:\\Windows\\Fonts\\arialbd.ttf",
]


def log(msg: str) -> None:
    print(f"[ig-ad] {msg}", flush=True)


def check_ffmpeg() -> None:
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            sys.exit(
                f"'{binary}' was not found on PATH. Install it first, e.g. on macOS:\n"
                f"    brew install ffmpeg"
            )


def probe_video(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json", path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ffprobe failed on '{path}':\n{result.stderr}")
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den) if float(den) != 0 else float(num)
    duration = float(data["format"]["duration"])
    return {"width": width, "height": height, "fps": fps, "duration": duration}


def extract_audio(input_path: str, audio_path: str) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", input_path, "-vn",
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-loglevel", "error", audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Audio extraction failed:\n{result.stderr}")


@dataclass
class CaptionChunk:
    text: str
    start: float
    end: float


def transcribe(audio_path: str, model_size: str, device: str, compute_type: str) -> List:
    log(f"Loading faster-whisper model '{model_size}' ({device}/{compute_type})...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(audio_path, word_timestamps=True)

    log(f"Transcribing (detected language: {info.language}, "
        f"{info.duration:.1f}s audio)...")
    words = []
    for segment in tqdm(segments, desc="  transcribe", unit="segment"):
        if segment.words:
            for w in segment.words:
                text = w.word.strip()
                if text:
                    words.append((text, w.start, w.end))
    return words


def group_words_into_chunks(
    words: List[Tuple[str, float, float]],
    chunk_size: int = 3,
    pause_gap: float = 0.6,
) -> List[CaptionChunk]:
    """Group whisper words into short 2-3 word caption chunks, breaking early on
    natural pauses so captions still line up with speech rhythm."""
    chunks: List[CaptionChunk] = []
    current: List[Tuple[str, float, float]] = []

    def flush():
        if current:
            text = " ".join(w[0] for w in current)
            chunks.append(CaptionChunk(text=text, start=current[0][1], end=current[-1][2]))
            current.clear()

    for i, word in enumerate(words):
        if current and (word[1] - current[-1][2]) > pause_gap:
            flush()
        current.append(word)
        if len(current) >= chunk_size:
            flush()
    flush()
    return chunks


def find_font(font_path_arg: Optional[str], size: int) -> ImageFont.FreeTypeFont:
    candidates = [font_path_arg] if font_path_arg else []
    candidates += FONT_CANDIDATES
    for path in candidates:
        if path and os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    log("WARNING: No bold sans-serif font found (Arial/Helvetica). "
        "Falling back to Pillow's default font. Pass --font-path to fix this.")
    return ImageFont.load_default()


class FaceTracker:
    """Tracks a smoothed face bounding box (in source-frame pixel coords) using
    an exponential moving average so the crop window doesn't jitter frame to frame."""

    def __init__(self, frame_w: int, frame_h: int, alpha: float = 0.12):
        self.alpha = alpha
        self.smoothed: Optional[Tuple[float, float, float, float]] = None
        # Default to a centered box until the first detection lands.
        default_w, default_h = frame_w * 0.3, frame_h * 0.3
        cx, cy = frame_w / 2, frame_h / 2
        self.smoothed = (cx - default_w / 2, cy - default_h / 2,
                          cx + default_w / 2, cy + default_h / 2)

    def update(self, detection_bbox: Optional[Tuple[float, float, float, float]]):
        if detection_bbox is None:
            return self.smoothed
        if self.smoothed is None:
            self.smoothed = detection_bbox
        else:
            a = self.alpha
            self.smoothed = tuple(
                a * new + (1 - a) * old for new, old in zip(detection_bbox, self.smoothed)
            )
        return self.smoothed


def compute_crop_rect(face_bbox: Tuple[float, float, float, float],
                       frame_w: int, frame_h: int,
                       vertical_bias: float = 0.45) -> Tuple[int, int, int, int]:
    """Return (x, y, w, h) crop window at TARGET_RATIO, centered horizontally on the
    face and biased slightly above center vertically to leave room for captions below."""
    fx1, fy1, fx2, fy2 = face_bbox
    face_cx = (fx1 + fx2) / 2
    face_cy = (fy1 + fy2) / 2

    if frame_w / frame_h > TARGET_RATIO:
        crop_h = frame_h
        crop_w = int(round(crop_h * TARGET_RATIO))
    else:
        crop_w = frame_w
        crop_h = int(round(crop_w / TARGET_RATIO))

    crop_x = int(round(face_cx - crop_w / 2))
    crop_y = int(round(face_cy - crop_h * vertical_bias))

    crop_x = max(0, min(crop_x, frame_w - crop_w))
    crop_y = max(0, min(crop_y, frame_h - crop_h))
    return crop_x, crop_y, crop_w, crop_h


def draw_caption(frame_bgr: np.ndarray, text: str, font: ImageFont.FreeTypeFont,
                  caption_top_hint: int, style: str = "dark") -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    display_text = text.upper()
    bbox = draw.textbbox((0, 0), display_text, font=font, stroke_width=2)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad_x, pad_y = 44, 26
    box_w = text_w + pad_x * 2
    box_h = text_h + pad_y * 2

    edge_margin = 56
    box_x = max(edge_margin, min((w - box_w) // 2, w - box_w - edge_margin))

    box_y = max(caption_top_hint, int(h * 0.55))
    box_y = max(edge_margin, min(box_y, h - box_h - edge_margin))

    if style == "light":
        box_fill = (255, 255, 255, 150)
        text_fill = (10, 10, 10, 235)
    else:
        box_fill = (0, 0, 0, 145)
        text_fill = (255, 255, 255, 235)

    draw.rounded_rectangle(
        [box_x, box_y, box_x + box_w, box_y + box_h], radius=18, fill=box_fill
    )
    text_x = box_x + pad_x - bbox[0]
    text_y = box_y + pad_y - bbox[1]
    draw.text((text_x, text_y), display_text, font=font, fill=text_fill)

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)


def apply_background_blur(cropped_bgr: np.ndarray, segmenter, blur_ksize: int) -> np.ndarray:
    rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    result = segmenter.process(rgb)
    mask = result.segmentation_mask  # float32, 0..1, higher = person
    # Feather the mask edges so the cutout doesn't look artificial/hard-edged.
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    mask_3ch = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    blurred = cv2.GaussianBlur(cropped_bgr, (k, k), 0)

    composite = (cropped_bgr.astype(np.float32) * mask_3ch +
                 blurred.astype(np.float32) * (1 - mask_3ch))
    return np.clip(composite, 0, 255).astype(np.uint8)


def compute_video_bitrate(duration_s: float, target_size_mb: float, audio_bitrate_bps: int) -> int:
    target_bits = target_size_mb * 8 * 1024 * 1024
    video_bitrate = int(target_bits / duration_s) - audio_bitrate_bps
    return max(1_800_000, min(video_bitrate, 10_000_000))


def start_ffmpeg_writer(output_path: str, input_video_path: str, width: int, height: int,
                         fps: float, video_bitrate: int, audio_bitrate: int) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0",
        "-i", input_video_path,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-b:v", str(video_bitrate), "-maxrate", str(int(video_bitrate * 1.5)),
        "-bufsize", str(int(video_bitrate * 2)),
        "-c:a", "aac", "-b:a", str(audio_bitrate),
        "-movflags", "+faststart",
        "-shortest",
        "-loglevel", "error",
        output_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def process_video(input_path: str, output_path: str, caption_chunks: List[CaptionChunk],
                   args: argparse.Namespace) -> None:
    meta = probe_video(input_path)
    src_w, src_h, fps, duration = meta["width"], meta["height"], meta["fps"], meta["duration"]
    log(f"Source video: {src_w}x{src_h} @ {fps:.2f}fps, {duration:.1f}s")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        sys.exit(f"Could not open video with OpenCV: {input_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    mp_face = mp.solutions.face_detection
    mp_selfie = mp.solutions.selfie_segmentation
    face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    segmenter = mp_selfie.SelfieSegmentation(model_selection=0)

    tracker = FaceTracker(src_w, src_h)
    font_size = max(28, int(TARGET_W * args.font_scale))
    font = find_font(args.font_path, font_size)

    audio_bitrate = 128_000
    video_bitrate = compute_video_bitrate(duration, args.target_size_mb, audio_bitrate)
    log(f"Target video bitrate: {video_bitrate / 1_000_000:.2f} Mbps "
        f"(aiming for ~{args.target_size_mb:.0f}MB output)")

    ffmpeg_proc = start_ffmpeg_writer(output_path, input_path, TARGET_W, TARGET_H,
                                       fps, video_bitrate, audio_bitrate)

    chunk_idx = 0
    n_chunks = len(caption_chunks)
    blur_k = args.blur_strength if args.blur_strength % 2 == 1 else args.blur_strength + 1

    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="  process", unit="frame")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_idx / fps

            rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detection_bbox = None
            det_result = face_detector.process(rgb_full)
            if det_result.detections:
                d = max(det_result.detections,
                        key=lambda d: d.location_data.relative_bounding_box.width *
                        d.location_data.relative_bounding_box.height)
                rbb = d.location_data.relative_bounding_box
                detection_bbox = (
                    rbb.xmin * src_w, rbb.ymin * src_h,
                    (rbb.xmin + rbb.width) * src_w, (rbb.ymin + rbb.height) * src_h,
                )
            face_bbox = tracker.update(detection_bbox)

            crop_x, crop_y, crop_w, crop_h = compute_crop_rect(face_bbox, src_w, src_h)
            cropped = frame[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]

            blurred_crop = apply_background_blur(cropped, segmenter, blur_k)
            final_frame = cv2.resize(blurred_crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)

            scale_x = TARGET_W / crop_w
            scale_y = TARGET_H / crop_h
            face_bottom_final = int((face_bbox[3] - crop_y) * scale_y)
            caption_top_hint = face_bottom_final + 50

            while chunk_idx < n_chunks - 1 and caption_chunks[chunk_idx].end < t:
                chunk_idx += 1
            active = caption_chunks[chunk_idx] if chunk_idx < n_chunks else None
            if active and active.start <= t <= active.end:
                final_frame = draw_caption(final_frame, active.text, font,
                                            caption_top_hint, style=args.caption_style)

            ffmpeg_proc.stdin.write(final_frame.tobytes())
            frame_idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        face_detector.close()
        segmenter.close()
        ffmpeg_proc.stdin.close()
        stderr = ffmpeg_proc.stderr.read().decode(errors="ignore")
        ret = ffmpeg_proc.wait()
        if ret != 0:
            sys.exit(f"ffmpeg encoding failed:\n{stderr}")


def main():
    parser = argparse.ArgumentParser(
        description="Turn a talking-head video into a polished 9:16 Instagram ad."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to the input video file.")
    parser.add_argument("-o", "--output-dir", required=True, help="Folder to save the output video in.")
    parser.add_argument("--model-size", default="small",
                         help="faster-whisper model size (tiny/base/small/medium/large-v3). Default: small")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Whisper device.")
    parser.add_argument("--compute-type", default="int8", help="faster-whisper compute type (default int8 for CPU speed).")
    parser.add_argument("--chunk-size", type=int, default=3, help="Max words per caption chunk (2-3 recommended).")
    parser.add_argument("--blur-strength", type=int, default=55, help="Gaussian blur kernel size for the background (odd int).")
    parser.add_argument("--caption-style", choices=["dark", "light"], default="dark",
                         help="dark = black box/white text, light = white box/black text.")
    parser.add_argument("--font-path", default=None, help="Path to a bold sans-serif .ttf/.ttc font.")
    parser.add_argument("--font-scale", type=float, default=0.055,
                         help="Caption font size as a fraction of output width (1080). Default 0.055 (~59px).")
    parser.add_argument("--target-size-mb", type=float, default=25.0, help="Target output file size in MB (20-30 recommended).")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"Input file not found: {args.input}")
    check_ffmpeg()
    os.makedirs(args.output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(args.input))[0]
    output_path = os.path.join(args.output_dir, f"{base_name}_ig_ad.mp4")
    tmp_audio_path = os.path.join(args.output_dir, f".{base_name}_audio.wav")

    log("Step 1/4: Extracting audio...")
    extract_audio(args.input, tmp_audio_path)

    log("Step 2/4: Transcribing speech with faster-whisper...")
    words = transcribe(tmp_audio_path, args.model_size, args.device, args.compute_type)
    if not words:
        sys.exit("No speech detected in the audio track.")
    caption_chunks = group_words_into_chunks(words, chunk_size=args.chunk_size)
    log(f"  Built {len(caption_chunks)} caption chunks from {len(words)} words.")

    log("Step 3/4: Processing video (face-aware crop, background blur, captions)...")
    process_video(args.input, output_path, caption_chunks, args)

    os.remove(tmp_audio_path)

    log("Step 4/4: Done.")
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    log(f"Output saved to: {output_path}")
    log(f"File size: {size_mb:.1f}MB")


if __name__ == "__main__":
    main()
