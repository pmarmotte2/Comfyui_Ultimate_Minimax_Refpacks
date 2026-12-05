"""Standalone source-media to H3 RefPack generator and upload endpoints."""
import json
import math
import re
import uuid
from pathlib import Path

import torch
from PIL import Image

from .h3_nodes import UltimateH3EncodeAudio, UltimateH3EncodeImages, UltimateH3EncodeVideo
from .h3_core import FORMAT, VERSION, validate_pack
from .nodes import ROOT, _pack_kind, _path, PACK_KIND_DIRS
from .storage import load_pack, save_pack

SOURCE_ROOT = ROOT / "_generator_sources"
SOURCE_ROOT.mkdir(parents=True, exist_ok=True)

try:
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.post("/ultimate-minimax-refpacks/generator-upload")
    async def _generator_upload_route(request):
        return web.json_response(await upload_generator_source(request))
except Exception:
    pass


def _safe_name(value):
    value = Path(value or "source").name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value) or "source"


def _kind_for_filename(filename):
    suffix = Path(filename).suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        return "image"
    if suffix in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".gif"}:
        return "video"
    if suffix in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}:
        return "audio"
    raise ValueError(f"Unsupported source file type: {suffix or '(none)'}.")


def _source_path(relative):
    candidate = (ROOT / relative).resolve()
    if not candidate.is_relative_to(SOURCE_ROOT.resolve()) or not candidate.is_file():
        raise ValueError("Invalid generator source file.")
    return candidate


def _image_tensor(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        pixels = torch.from_numpy(__import__("numpy").array(image)).float() / 255.0
    return pixels.unsqueeze(0)


def _video_frames(path):
    import av
    container = av.open(str(path))
    stream = next((s for s in container.streams if s.type == "video"), None)
    if stream is None:
        container.close()
        raise ValueError("Video source has no video stream.")
    fps = float(stream.average_rate or stream.base_rate or 24.0)
    frames = [torch.from_numpy(frame.to_ndarray(format="rgb24")).float() / 255.0 for frame in container.decode(stream)]
    container.close()
    if not frames:
        raise ValueError("Video source contains no frames.")
    return torch.stack(frames), fps


def _audio_object(path):
    import av
    container = av.open(str(path))
    stream = next((s for s in container.streams if s.type == "audio"), None)
    if stream is None:
        container.close()
        raise ValueError("Audio source has no audio stream.")
    rate = int(stream.rate or 32000)
    chunks = []
    for frame in container.decode(stream):
        data = frame.to_ndarray()
        if data.ndim == 1:
            data = data[None, :]
        elif data.shape[0] > data.shape[-1] and data.shape[-1] <= 8:
            data = data.T
        chunks.append(torch.from_numpy(data).float())
    container.close()
    if not chunks:
        raise ValueError("Audio source contains no samples.")
    waveform = torch.cat(chunks, dim=-1).unsqueeze(0)
    peak = waveform.abs().max()
    if peak > 1:
        waveform = waveform / peak
    return {"waveform": waveform, "sample_rate": rate}


def _video_preview(path, relative):
    import av
    preview = path.with_suffix(".gif")
    if preview.exists():
        return str(preview.relative_to(ROOT)).replace("\\", "/")
    container = av.open(str(path)); stream = next(s for s in container.streams if s.type == "video")
    frames = []
    for i, frame in enumerate(container.decode(stream)):
        if i % max(1, int(float(stream.average_rate or 24) / 8)) == 0:
            image = Image.fromarray(frame.to_ndarray(format="rgb24"))
            image.thumbnail((480, 270)); frames.append(image.convert("RGB"))
        if len(frames) >= 48:
            break
    container.close()
    if frames:
        frames[0].save(preview, format="GIF", save_all=True, append_images=frames[1:], duration=125, loop=0)
        return str(preview.relative_to(ROOT)).replace("\\", "/")
    return relative


async def upload_generator_source(request):
    reader = await request.multipart()
    field = await reader.next()
    if field is None or not field.filename:
        from aiohttp import web
        raise web.HTTPBadRequest(text="Missing source file.")
    original = _safe_name(field.filename)
    kind = _kind_for_filename(original)
    folder = SOURCE_ROOT / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / original
    with destination.open("wb") as output:
        while chunk := await field.read_chunk(1024 * 1024):
            output.write(chunk)
    relative = str(destination.relative_to(ROOT)).replace("\\", "/")
    preview = relative
    if kind == "video":
        preview = _video_preview(destination, relative)
    return {"kind": kind, "source": relative, "preview": preview, "name": Path(original).stem}


class UltimateH3RefPackGenerator:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "pack_name": ("STRING", {"default": "my_refpack"}),
            "generator_manifest": ("STRING", {"default": "[]", "multiline": False}),
            "reference_megapixels": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 8.0, "step": 0.05}),
        }, "optional": {"audio_vae": ("VAE",)}}

    RETURN_TYPES = ("ULTIMATE_REFPACK", "STRING")
    RETURN_NAMES = ("refpack", "filename")
    FUNCTION = "generate"
    CATEGORY = "Ultimate MiniMax H3/RefPacks"
    OUTPUT_NODE = True
    DESCRIPTION = "Import image, video and audio source files, encode them with native H3 VAEs, and save one typed RefPack."

    def generate(self, vae, pack_name, generator_manifest, reference_megapixels, audio_vae=None):
        try:
            manifest = json.loads(generator_manifest or "[]")
        except (TypeError, ValueError) as exc:
            raise ValueError("Generator manifest is not valid JSON.") from exc
        if not isinstance(manifest, list) or not manifest:
            raise ValueError("Add at least one source file.")
        entries = []
        encoder_names = []
        for item in manifest:
            kind = item.get("kind")
            if item.get("existing"):
                existing = item["existing"]
                first = Path(existing).parts[0].lower() if Path(existing).parts and Path(existing).parts[0].lower() in PACK_KIND_DIRS else None
                pack = load_pack(_path(existing, first))
                entries.extend(pack["entries"])
                encoder_names.append(pack.get("encoder_class", "unspecified"))
                continue
            source = _source_path(item.get("source", ""))
            if kind == "image":
                images = _image_tensor(source)
                pack = UltimateH3EncodeImages().encode(vae, images, Path(pack_name).stem, reference_megapixels=reference_megapixels)[0]
            elif kind == "video":
                frames, fps = _video_frames(source)
                pack = UltimateH3EncodeVideo().encode(vae, frames, fps, Path(pack_name).stem, reference_megapixels, "pad final frame")[0]
            elif kind == "audio":
                if audio_vae is None:
                    raise ValueError("Connect an H3 audio VAE to generate an audio RefPack.")
                pack = UltimateH3EncodeAudio().encode(audio_vae, _audio_object(source), Path(pack_name).stem)[0]
            else:
                raise ValueError(f"Unsupported generator media type: {kind}.")
            entries.extend(pack["entries"])
            encoder_names.append(pack.get("encoder_class", "unspecified"))
        target = "h3" if all(entry["kind"] == "image" for entry in entries) else "h3_video"
        combined = validate_pack({"format": FORMAT, "version": VERSION, "name": Path(pack_name).stem,
                                  "target": target, "source_target": target,
                                  "encoder_class": ",".join(dict.fromkeys(encoder_names)), "entries": entries})
        kind = _pack_kind(combined)
        filename = pack_name if str(pack_name).endswith(".safetensors") else f"{pack_name}.safetensors"
        saved = save_pack(combined, _path(filename, kind), overwrite=True)
        display = str(Path(saved).relative_to(ROOT)).replace("\\", "/")
        return {"ui": {"text": [f"Saved {display}: {len(entries)} reference(s)."]}, "result": (combined, display)}
