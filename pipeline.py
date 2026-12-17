#!/usr/bin/env python3
"""
yt-dlp -> ClipsAI pipeline (no posting).

    python3 pipeline.py process "<video url>" --run-dir runs/abc

Writes into the run folder:
    source.mp4, source.info.json, clips/clipNN_9x16.mp4, clips.json
Prints lines starting with "[stage]" that the dashboard shows as progress.
HF_TOKEN (HuggingFace) must be set in the environment for speaker detection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import load_env  # noqa: E402
import signals  # noqa: E402  (clip scoring: replay, loudness, chat, "clip it", ...)

load_env()  # reads HF_TOKEN etc. from .env without overriding the real environment

YTDLP_DIR = os.environ.get("YTDLP_DIR", "/home/claude/src/ytdlp/yt-dlp-master")
CLIPSAI_DIR = os.environ.get("CLIPSAI_DIR", "/home/claude/src/clipsai/clipsai-main")


def download(url: str, run_dir: Path) -> Path:
    sys.path.insert(0, YTDLP_DIR)
    import yt_dlp

    opts = {
        "outtmpl": str(run_dir / "source.%(ext)s"),
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",  # needs ffmpeg to merge
        "merge_output_format": "mp4",
        "noplaylist": True,
        "restrictfilenames": True,
        # YouTube chat replay (-> "interactive" signal). Quietly skipped if there is none.
        "writesubtitles": True,
        "subtitleslangs": ["live_chat"],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(info["requested_downloads"][0]["filepath"])
    (run_dir / "source.info.json").write_text(json.dumps(
        {"url": url, "title": info.get("title"), "uploader": info.get("uploader"),
         "duration": info.get("duration"),
         "heatmap": info.get("heatmap")}, indent=2))  # YouTube "most replayed", else null
    print(f"[download] done: {path.name}", flush=True)
    return path


def make_clips(source: Path, run_dir: Path, max_clips: int, min_len: int,
               max_len: int, whisper_model: str | None) -> list[dict]:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        sys.exit("HF_TOKEN is not configured (add it to .env). Speaker detection needs it.")

    sys.path.insert(0, CLIPSAI_DIR)
    from clipsai import ClipFinder, MediaEditor, Transcriber, VideoFile, resize

    clips_dir = run_dir / "clips"
    clips_dir.mkdir(exist_ok=True)

    print("[transcribe] transcribing audio (slow on CPU)...", flush=True)
    transcription = Transcriber(model_size=whisper_model).transcribe(
        audio_file_path=str(source))

    print("[find] looking for clips...", flush=True)
    finder_clips = ClipFinder(min_clip_duration=min_len, max_clip_duration=max_len
                              ).find_clips(transcription=transcription)

    print("[score] measuring replays, loudness, chat and \"clip it\" moments...", flush=True)
    info = json.loads((run_dir / "source.info.json").read_text())
    chat_file = next(iter(sorted(run_dir.glob("source*live_chat*"))), None)
    words = transcription.get_word_info()
    sentences = transcription.get_sentence_info()
    duration = info.get("duration") or max([w["end_time"] or 0 for w in words] + [0])
    analyzer = signals.Analyzer(
        duration=duration, words=words, sentences=sentences,
        heatmap=info.get("heatmap"), loud_db=signals.audio_loudness(str(source)),
        chat=signals.chat_times(str(chat_file) if chat_file else None))
    used = [n for n, ok in (("replay heatmap", bool(info.get("heatmap"))),
                            ("chat replay", bool(analyzer.chat_rate)),
                            ("loudness", bool(analyzer.db)),
                            ('"clip it" phrases', bool(analyzer.phrases))) if ok]
    print(f"[score] signals available: {', '.join(used) or 'transcript only'}", flush=True)
    found = analyzer.pick([(c.start_time, c.end_time) for c in finder_clips],
                          min_len, max_len, max_clips,
                          info.get("title") or "", info.get("uploader") or "")
    if not found:
        sys.exit(f"No clips between {min_len}s and {max_len}s were found.")

    editor = MediaEditor()
    source_vf = VideoFile(str(source))
    # Register every planned clip up front (best first) so the library shows them as "processing".
    out: list[dict] = [{"file": None, "status": "processing", "start": c["start"],
                        "end": c["end"], "transcript": c["transcript"], "score": c["score"],
                        "signals": c["signals"], "bonus": c["bonus"], "reasons": c["reasons"],
                        "title": c["title"], "hashtags": c["hashtags"]} for c in found]
    (run_dir / "clips.json").write_text(json.dumps(out, indent=2))
    for i, clip in enumerate(found, 1):
        raw = clips_dir / f"clip{i:02d}_raw.mp4"
        final = clips_dir / f"clip{i:02d}_9x16.mp4"
        print(f"[clip {i}/{len(found)}] score {clip['score']}  "
              f"{clip['start']:.0f}s-{clip['end']:.0f}s", flush=True)
        # Re-encode on trim so the cut is frame-accurate.
        editor.trim(media_file=source_vf, start_time=clip["start"],
                    end_time=clip["end"], trimmed_media_file_path=str(raw),
                    video_codec="libx264", audio_codec="aac")
        # resize() only computes speaker-following crop boxes; resize_video applies them.
        crops = resize(video_file_path=str(raw), pyannote_auth_token=hf_token,
                       aspect_ratio=(9, 16))
        editor.resize_video(original_video_file=VideoFile(str(raw)),
                            resized_video_file_path=str(final),
                            width=crops.crop_width, height=crops.crop_height,
                            segments=[s.to_dict() for s in crops.segments])
        raw.unlink(missing_ok=True)
        out[i - 1].update(file=f"clips/{final.name}", status="ready")
        (run_dir / "clips.json").write_text(json.dumps(out, indent=2))  # live updates
    print(f"[done] {len(out)} clips", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process")
    p.add_argument("url")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--max-clips", type=int, default=5)
    p.add_argument("--min-len", type=int, default=20)
    p.add_argument("--max-len", type=int, default=90)
    p.add_argument("--whisper-model", default=None)
    a = ap.parse_args()
    a.run_dir.mkdir(parents=True, exist_ok=True)
    src = download(a.url, a.run_dir)
    make_clips(src, a.run_dir, a.max_clips, a.min_len, a.max_len, a.whisper_model)


if __name__ == "__main__":
    main()
