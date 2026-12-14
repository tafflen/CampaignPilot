"""Multimodal VLM creative inspector with OpenCV timestamp sampling and disk cache."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Optional

import cv2

from src.config import Settings, estimate_cost_usd
from src.data_loader import DatasetLoader

_CACHE_LOCK = threading.Lock()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_cache(cache_file: Path) -> dict[str, Any]:
    if not cache_file.exists():
        return {}
    try:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache_file: Path, data: dict[str, Any]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cache_file)


def extract_video_keyframes(video_path: Path, max_frames: int = 16) -> tuple[float, list[tuple[str, bytes]]]:
    """Extract evenly/1s-spaced JPEG keyframes with MM:SS timestamps using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (total_frames / fps) if (fps > 0 and total_frames > 0) else 0.0
        step_sec = 1.0 if duration_sec <= max_frames else duration_sec / max_frames

        frames: list[tuple[str, bytes]] = []
        t = 0.0
        seen_idx: set[int] = set()
        while t <= max(duration_sec, 0.0) and len(frames) < max_frames:
            frame_idx = min(max(0, int(round(t * fps))), max(0, total_frames - 1))
            if frame_idx in seen_idx and total_frames > 1:
                t += step_sec
                continue
            seen_idx.add(frame_idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break
            # Resize if very large to keep VLM tokens efficient
            h, w = frame.shape[:2]
            if max(h, w) > 768:
                scale = 768.0 / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_enc:
                sec = int(t)
                ts = f"{sec // 60:02d}:{sec % 60:02d}"
                frames.append((ts, buf.tobytes()))
            if total_frames <= 1 or duration_sec <= 0:
                break
            t += step_sec
        return round(duration_sec, 2), frames
    finally:
        cap.release()


def _call_gemini_vlm(
    settings: Settings,
    media_path: Path,
    prompt: str,
) -> tuple[str, int, int]:
    from google import genai
    from google.genai import types

    client = genai.Client()
    ext = media_path.suffix.lower()
    raw_bytes = media_path.read_bytes()

    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else f"image/{ext.lstrip('.')}"
        contents: list[Any] = [types.Part.from_bytes(data=raw_bytes, mime_type=mime), prompt]
    elif ext == ".mp4" and len(raw_bytes) <= 18 * 1024 * 1024:
        contents = [types.Part.from_bytes(data=raw_bytes, mime_type="video/mp4"), prompt]
    else:
        duration_sec, keyframes = extract_video_keyframes(media_path)
        contents = [f"Video duration: {duration_sec}s. Keyframes with timestamps:"]
        for ts, jpg in keyframes:
            contents.append(f"Timestamp {ts}:")
            contents.append(types.Part.from_bytes(data=jpg, mime_type="image/jpeg"))
        contents.append(prompt)

    resp = client.models.generate_content(
        model=settings.vlm_model,
        contents=contents,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    usage = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    return (resp.text or "").strip(), in_tok, out_tok


def _call_anthropic_vlm(
    settings: Settings,
    media_path: Path,
    prompt: str,
) -> tuple[str, int, int]:
    import anthropic

    client = anthropic.Anthropic()
    ext = media_path.suffix.lower()
    content_blocks: list[dict[str, Any]] = []

    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else f"image/{ext.lstrip('.')}"
        b64 = base64.standard_b64encode(media_path.read_bytes()).decode("ascii")
        content_blocks.append(
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
        )
    else:
        duration_sec, keyframes = extract_video_keyframes(media_path)
        content_blocks.append(
            {"type": "text", "text": f"Video duration: {duration_sec}s. Sampled frames:"}
        )
        for ts, jpg in keyframes:
            b64 = base64.standard_b64encode(jpg).decode("ascii")
            content_blocks.append({"type": "text", "text": f"Timestamp {ts}:"})
            content_blocks.append(
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}
            )

    content_blocks.append({"type": "text", "text": prompt})
    resp = client.messages.create(
        model=settings.vlm_model,
        max_tokens=1000,
        messages=[{"role": "user", "content": content_blocks}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    in_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
    return text, in_tok, out_tok


def _has_vlm_credentials(provider: str) -> bool:
    import os

    if provider == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY"))
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def inspect_creative(
    loader: DatasetLoader,
    settings: Settings,
    ad_id: str,
    focus_question: Optional[str] = None,
) -> dict[str, Any]:
    """Return ad copy, CTA, and cached VLM visual/video timestamp analysis for an ad_id."""
    ad = loader.get_ad(ad_id)
    if ad is None:
        return {"error": f"Unknown ad_id: {ad_id}"}

    rel_media = ad["media_path"] or ""
    media_abs = loader.dataset_dir / rel_media if rel_media else None
    result: dict[str, Any] = {
        "ad_id": ad["ad_id"],
        "campaign_id": ad["campaign_id"],
        "ad_source": ad["ad_source"],
        "brand": ad["brand"],
        "ad_copy": ad["ad_copy"],
        "cta": ad["cta"],
        "media_path": rel_media,
        "visual_analysis": None,
        "cache_hit": False,
        "vlm_usage": {"model": None, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
    }

    if not media_abs or not media_abs.exists():
        result["visual_analysis"] = "Text-only ad (no image or video media asset)."
        return result

    fhash = _file_hash(media_abs)
    cache_key = f"{rel_media}:{fhash}"
    cache_file = settings.cache_dir / "creative_cache.json"

    with _CACHE_LOCK:
        cache = _load_cache(cache_file)
        if cache_key in cache:
            entry = cache[cache_key]
            result["visual_analysis"] = entry["visual_analysis"]
            result["cache_hit"] = True
            return result

    if not _has_vlm_credentials(settings.provider):
        result["visual_analysis"] = (
            f"Media file exists ({media_abs.name}), but VLM API key is not configured in environment."
        )
        return result

    ext = media_abs.suffix.lower()
    if ext == ".mp4":
        prompt = (
            "Inspect this ad video concisely (<180 words). Give a factual timestamped summary "
            "(MM:SS-MM:SS from 00:00): (1) opening hook/scene, (2) product/app/offer demos with exact "
            "timestamps, (3) verbatim on-screen text/CTA overlays, (4) any visual friction."
        )
    else:
        prompt = (
            "Inspect this ad image concisely (<120 words). Give factual details: "
            "(1) main subject, item/object counts, setting, (2) verbatim visible text/badges/CTA, "
            "(3) any visual friction or mismatch."
        )
    if focus_question:
        prompt += f"\nSpecific context to note if visible: {focus_question}"

    if settings.provider == "anthropic":
        analysis, in_tok, out_tok = _call_anthropic_vlm(settings, media_abs, prompt)
    else:
        analysis, in_tok, out_tok = _call_gemini_vlm(settings, media_abs, prompt)

    cost = estimate_cost_usd(settings.vlm_model, in_tok, out_tok)
    with _CACHE_LOCK:
        cache = _load_cache(cache_file)
        cache[cache_key] = {
            "ad_id": ad_id,
            "media_path": rel_media,
            "vlm_model": settings.vlm_model,
            "visual_analysis": analysis,
        }
        _save_cache(cache_file, cache)

    result["visual_analysis"] = analysis
    result["vlm_usage"] = {
        "model": settings.vlm_model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": round(cost, 6),
    }
    return result
