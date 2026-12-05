"""Non-pickle, atomic, versioned reference containers."""
import json
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file

from .core import FORMAT, VERSION, validate_pack, validate_references

META_KEY = "ultimate_refpack"


def _preview_frames(pack):
    """Convert image/video RefPack vision tensors to RGB PIL frames for a sidecar GIF."""
    from PIL import Image

    entries = pack.get("entries", [])
    kinds = {entry.get("kind") for entry in entries}
    if not entries or not kinds <= {"image", "video", "audio"} or not kinds & {"image", "video"}:
        return None
    frames = []
    for entry in entries:
        if entry.get("kind") == "audio":
            continue
        vision = entry.get("vision")
        if vision is None or vision.ndim != 4 or vision.shape[0] < 1:
            raise ValueError("Image/video RefPack entries need vision frames to create the GIF preview.")
        for frame in vision:
            array = (frame.detach().cpu().float().clamp(0, 1).mul(255).byte().numpy())
            frames.append(Image.fromarray(array[..., :3], mode="RGB"))
    width = max(frame.width for frame in frames)
    height = max(frame.height for frame in frames)
    normalized = []
    for frame in frames:
        if frame.size != (width, height):
            canvas = Image.new("RGB", (width, height), (0, 0, 0))
            canvas.paste(frame, ((width - frame.width) // 2, (height - frame.height) // 2))
            frame = canvas
        normalized.append(frame)
    return normalized


def _save_image_preview_gif(pack, destination, overwrite):
    frames = _preview_frames(pack)
    if frames is None:
        return None
    from PIL import Image

    gif_path = Path(destination).with_suffix(".gif")
    if gif_path.exists() and not overwrite:
        raise ValueError(f"{gif_path.name} already exists. Enable overwrite or choose a different name.")
    fd, temporary = tempfile.mkstemp(prefix=".refpack-preview-", suffix=".gif", dir=gif_path.parent)
    os.close(fd)
    try:
        frames[0].save(temporary, format="GIF", save_all=True, append_images=frames[1:],
                       duration=800, loop=0, optimize=False)
        os.replace(temporary, gif_path)
        if len(frames) == 1 and all(entry.get("kind") == "image" for entry in pack.get("entries", [])):
            png_path = Path(destination).with_suffix(".png")
            png_fd, png_temporary = tempfile.mkstemp(prefix=".refpack-preview-", suffix=".png", dir=png_path.parent)
            os.close(png_fd)
            try:
                frames[0].save(png_temporary, format="PNG")
                os.replace(png_temporary, png_path)
            finally:
                if os.path.exists(png_temporary):
                    os.unlink(png_temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return str(gif_path)


def _save_audio_preview(pack, destination, overwrite):
    entries = [entry for entry in pack.get("entries", []) if entry.get("kind") == "audio"]
    if not entries:
        return None
    waveform = entries[0].get("audio_waveform")
    sample_rate = entries[0].get("source_sample_rate")
    if waveform is None or waveform.ndim != 3 or waveform.shape[0] != 1:
        return None
    if not isinstance(sample_rate, (int, float)) or sample_rate <= 0:
        raise ValueError("Audio RefPack needs a valid source sample rate to create the WAV preview.")
    import wave

    wav_path = Path(destination).with_suffix(".wav")
    if wav_path.exists() and not overwrite:
        raise ValueError(f"{wav_path.name} already exists. Enable overwrite or choose a different name.")
    samples = waveform[0].detach().cpu().float().clamp(-1, 1).mul(32767).short()
    pcm = samples.transpose(0, 1).contiguous().numpy().tobytes()
    fd, temporary = tempfile.mkstemp(prefix=".refpack-audio-", suffix=".wav", dir=wav_path.parent)
    os.close(fd)
    try:
        with wave.open(temporary, "wb") as output:
            output.setnchannels(int(samples.shape[0]))
            output.setsampwidth(2)
            output.setframerate(round(sample_rate))
            output.writeframes(pcm)
        os.replace(temporary, wav_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return str(wav_path)


def save_pack(pack, destination, overwrite=False):
    validate_pack(pack)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise ValueError(f"{destination.name} already exists. Enable overwrite or choose a different name.")
    preview_kinds = {entry.get("kind") for entry in pack.get("entries", [])}
    if preview_kinds & {"image", "video"}:
        gif_path = destination.with_suffix(".gif")
        if gif_path.exists() and not overwrite:
            raise ValueError(f"{gif_path.name} already exists. Enable overwrite or choose a different name.")
    if "audio" in preview_kinds:
        wav_path = destination.with_suffix(".wav")
        if wav_path.exists() and not overwrite:
            raise ValueError(f"{wav_path.name} already exists. Enable overwrite or choose a different name.")
    tensors, manifest = {}, {k: v for k, v in pack.items() if k != "entries"}
    manifest["entries"] = []
    for i, e in enumerate(pack["entries"]):
        record = {k: v for k, v in e.items() if k not in ("latent", "vision", "audio_latent", "audio_waveform")}
        for field in ("latent", "vision", "audio_latent", "audio_waveform"):
            if field not in e:
                continue
            key = f"references.{i}.{field}"
            tensors[key] = e[field].detach().cpu().contiguous().clone()
            record[field + "_key"] = key
        manifest["entries"].append(record)
    path = _write_container(tensors, {META_KEY: json.dumps(manifest, ensure_ascii=False)}, destination, overwrite)
    _save_image_preview_gif(pack, destination, overwrite)
    _save_audio_preview(pack, destination, overwrite)
    return path


def load_pack(source):
    with safe_open(str(source), framework="pt", device="cpu") as f:
        raw = (f.metadata() or {}).get(META_KEY)
        if raw is None:
            raise ValueError("This is not an Ultimate MiniMax RefPack.")
        manifest = json.loads(raw)
        if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
            raise ValueError("Unsupported RefPack format or version.")
        entries = []
        for record in manifest.get("entries", []):
            e = dict(record)
            for field in ("latent", "vision", "audio_latent", "audio_waveform"):
                if field + "_key" not in e:
                    continue
                key = e.pop(field + "_key")
                e[field] = f.get_tensor(key).clone()
            entries.append(e)
    manifest["entries"] = entries
    return validate_pack(manifest)


REFERENCES_META_KEY = "ultimate_references"
REFERENCES_FORMAT = "ultimate.references"
REFERENCES_VERSION = 1
REFERENCES_SUFFIX = ".references.safetensors"
TENSOR_FIELDS = ("latent", "vision", "audio_latent", "audio_waveform")


def _write_container(tensors, metadata, destination, overwrite):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise ValueError(f"{destination.name} already exists. Enable overwrite or choose a different name.")
    fd, temporary = tempfile.mkstemp(prefix=".refpack-", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        save_file(tensors, temporary, metadata=metadata)
        # Explicit overwrite is required; avoid silently replacing a concurrently saved file.
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
            os.unlink(temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return str(destination)


def save_references(references, destination, overwrite=False):
    """Embed the entire ordered reference set and tensors in one independent file."""
    validate_references(references)
    tensors = {}
    stored = {k: v for k, v in references.items() if k != "groups"}
    stored["groups"] = []
    for gi, group in enumerate(references["groups"]):
        saved_group = {k: v for k, v in group.items() if k not in ("entries", "alias")}
        saved_group["entries"] = []
        for ei, entry in enumerate(group["entries"]):
            record = {k: v for k, v in entry.items() if k not in TENSOR_FIELDS}
            for field in TENSOR_FIELDS:
                if field not in entry:
                    continue
                key = f"groups.{gi}.entries.{ei}.{field}"
                tensors[key] = entry[field].detach().cpu().contiguous().clone()
                record[field + "_key"] = key
            saved_group["entries"].append(record)
        stored["groups"].append(saved_group)
    manifest = {"format": REFERENCES_FORMAT, "version": REFERENCES_VERSION,
                "name": Path(destination).name.removesuffix(REFERENCES_SUFFIX), "references": stored}
    return _write_container(tensors, {REFERENCES_META_KEY: json.dumps(manifest, ensure_ascii=False)}, destination, overwrite)


def load_references(source):
    with safe_open(str(source), framework="pt", device="cpu") as f:
        raw = (f.metadata() or {}).get(REFERENCES_META_KEY)
        if raw is None:
            raise ValueError("This is not a saved RefPacks reference set. Use Load RefPack for individual packs.")
        manifest = json.loads(raw)
        if manifest.get("format") != REFERENCES_FORMAT or manifest.get("version") != REFERENCES_VERSION:
            raise ValueError("Unsupported RefPacks reference-set format or version.")
        stored = manifest.get("references")
        if not isinstance(stored, dict) or not isinstance(stored.get("groups"), list):
            raise ValueError("Invalid reference-set manifest.")
        for group in stored["groups"]:
            for entry in group.get("entries", []):
                for field in TENSOR_FIELDS:
                    key = entry.pop(field + "_key", None)
                    if key is not None:
                        entry[field] = f.get_tensor(key).clone()
    return validate_references(stored)
