"""Shared RefPack preparation, persistence and receiver nodes."""
import time
from pathlib import Path
import torch
import folder_paths
from .core import FORMAT, VERSION, ROLES, add_pack, validate_pack, merge_bundles
from .storage import load_pack, save_pack, load_references, save_references, REFERENCES_SUFFIX
from .diagnostics import log
CATEGORY = "Ultimate MiniMax H3/RefPacks"
PACK_TYPE = "ULTIMATE_REFPACK"
SET_TYPE = "ULTIMATE_REFERENCES"
ROOT = Path(folder_paths.models_dir) / "refpacks"
ROOT.mkdir(parents=True, exist_ok=True)
folder_paths.add_model_folder_path("ultimate_minimax_refpacks", str(ROOT))
REFERENCES_ROOT = ROOT / "references"
REFERENCES_ROOT.mkdir(parents=True, exist_ok=True)
folder_paths.add_model_folder_path("ultimate_minimax_refpacks_references", str(REFERENCES_ROOT))

PACK_KIND_DIRS = {"image": "image", "video": "video", "audio": "audio", "scene": "scene"}


def _pack_kind(refpack):
    kinds = {entry.get("kind") for entry in refpack.get("entries", [])}
    if not kinds or not kinds <= {"image", "video", "audio"}:
        raise ValueError("A RefPack must contain only one supported media type: image, video or audio.")
    return next(iter(kinds)) if len(kinds) == 1 else "scene"


def _path(name, kind=None):
    if not name or Path(name).is_absolute():
        raise ValueError("Select a relative file name inside models/refpacks.")
    relative = Path(name)
    if kind is not None:
        if kind not in PACK_KIND_DIRS:
            raise ValueError(f"Unsupported RefPack media type: {kind}.")
        if relative.parts and relative.parts[0].lower() == PACK_KIND_DIRS[kind]:
            relative = Path(*relative.parts[1:])
        candidate = (ROOT / PACK_KIND_DIRS[kind] / relative).resolve()
    else:
        candidate = (ROOT / relative).resolve()
    if not candidate.is_relative_to(ROOT.resolve()):
        raise ValueError("Reference paths must remain inside models/refpacks.")
    return candidate


def _files():
    files = []
    for kind in PACK_KIND_DIRS.values():
        directory = ROOT / kind
        if directory.exists():
            files.extend(str(path.relative_to(ROOT)).replace("\\", "/") for path in directory.rglob("*.safetensors"))
    # Keep legacy root-level RefPacks loadable after the directory migration.
    files.extend(str(path.relative_to(ROOT)).replace("\\", "/") for path in ROOT.glob("*.safetensors"))
    return sorted({f for f in files if not f.endswith(REFERENCES_SUFFIX)})


def _scene_assets():
    assets = []
    for kind in PACK_KIND_DIRS.values():
        directory = ROOT / kind
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*.safetensors")):
            relative = str(path.relative_to(ROOT)).replace("\\", "/")
            sidecar = path.with_suffix(".wav" if kind == "audio" else ".gif")
            if kind == "image" and path.with_suffix(".png").exists():
                sidecar = path.with_suffix(".png")
            audio_sidecar = path.with_suffix(".wav")
            assets.append({"kind": kind, "filename": relative, "name": path.stem,
                           "preview": str(sidecar.relative_to(ROOT)).replace("\\", "/") if sidecar.exists() else None,
                           "audio_preview": str(audio_sidecar.relative_to(ROOT)).replace("\\", "/") if kind == "scene" and audio_sidecar.exists() else None})
    return assets


try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/ultimate-minimax-refpacks/scene-assets")
    async def _scene_assets_route(request):
        return web.json_response(_scene_assets())

    @PromptServer.instance.routes.get("/ultimate-minimax-refpacks/scene-preview")
    async def _scene_preview_route(request):
        relative = request.query.get("file", "")
        candidate = (ROOT / relative).resolve()
        if not candidate.is_relative_to(ROOT.resolve()) or candidate.suffix.lower() not in {".gif", ".wav", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp3", ".flac", ".ogg", ".m4a", ".aac"} or not candidate.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(candidate)
except Exception:
    pass


class UltimateSaveRefPack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"refpack": (PACK_TYPE,), "filename": ("STRING", {"default": "character", "tooltip": "RefPack name or relative path. The .safetensors extension is added automatically. Connect the same text to the encoder name and this input."}), "overwrite": ("BOOLEAN", {"default": False})}}
    RETURN_TYPES = (PACK_TYPE, "STRING")
    RETURN_NAMES = ("refpack", "filename")
    FUNCTION = "save"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True
    DESCRIPTION = "Save a RefPack inside models/refpacks. The .safetensors extension is automatic; the same plain text can feed the encoder name and this filename. Existing filenames with the extension remain supported."

    def save(self, refpack, filename, overwrite):
        if not filename.endswith(".safetensors"):
            filename += ".safetensors"
        kind = _pack_kind(refpack)
        path = save_pack(refpack, _path(filename, kind), overwrite)
        preview_kinds = {e.get("kind") for e in refpack.get("entries", [])}
        has_preview = preview_kinds and len(preview_kinds) == 1 and preview_kinds <= {"image", "video"}
        sidecar = Path(path).with_suffix(".gif") if has_preview else None
        audio_sidecar = Path(path).with_suffix(".wav") if kind == "audio" else None
        preview = f" Companion file: {sidecar.name}." if sidecar is not None else (f" Companion file: {audio_sidecar.name}." if audio_sidecar is not None else "")
        display_name = str(Path(path).relative_to(ROOT)).replace("\\", "/")
        text = f"Saved {display_name}: {len(refpack['entries'])} reference(s), {Path(path).stat().st_size:,} bytes.{preview}"
        return {"ui": {"text": [text]}, "result": (refpack, display_name)}


class UltimateLoadRefPack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": (_files(),), "enabled": ("BOOLEAN", {"default": True})}}
    RETURN_TYPES = (PACK_TYPE,)
    RETURN_NAMES = ("refpack",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, filename, enabled):
        if not enabled:
            return (None,)
        started = time.perf_counter()
        relative = Path(filename)
        kind = relative.parts[0].lower() if relative.parts and relative.parts[0].lower() in PACK_KIND_DIRS else None
        result = load_pack(_path(filename, kind))
        result["source_file"] = filename
        log(f"Loaded {filename}: {time.perf_counter()-started:.3f}s")
        return (result,)

    @classmethod
    def IS_CHANGED(cls, filename, enabled):
        if not enabled:
            return "disabled"
        p = _path(filename)
        if not p.exists():
            return "missing"
        s = p.stat()
        return (s.st_mtime_ns, s.st_size)



def _references_path(name):
    if not name or Path(name).is_absolute():
        raise ValueError("Select a relative file name inside models/refpacks/references.")
    candidate = (REFERENCES_ROOT / name).resolve()
    if not candidate.is_relative_to(REFERENCES_ROOT.resolve()):
        raise ValueError("Reference-set paths must remain inside models/refpacks/references.")
    return candidate


def _reference_files():
    files = folder_paths.get_filename_list("ultimate_minimax_refpacks_references")
    return sorted({f for f in files if f.endswith(REFERENCES_SUFFIX)})


class UltimateSaveRefPacksReferences:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"references": (SET_TYPE,),
            "filename": ("STRING", {"default": "scene", "tooltip": "Reference-set name or relative path. The .references.safetensors extension is automatic. All pack data, roles and ordering are embedded in one file."}),
            "overwrite": ("BOOLEAN", {"default": False})}}
    RETURN_TYPES = (SET_TYPE, "STRING")
    RETURN_NAMES = ("references", "filename")
    FUNCTION = "save"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True
    DESCRIPTION = "Save the complete assembled reference set into one independent file in models/refpacks/references. Preserve group and entry order, names, role IDs, encoder metadata and all cached tensors. Overwriting requires the overwrite toggle."

    def save(self, references, filename, overwrite):
        if not filename.strip():
            raise ValueError("Enter a reference-set filename.")
        if not filename.endswith(REFERENCES_SUFFIX):
            filename = filename.removesuffix(".safetensors") + REFERENCES_SUFFIX
        path = save_references(references, _references_path(filename), overwrite)
        text = f"Saved {filename}: {len(references['groups'])} pack group(s), {sum(len(g['entries']) for g in references['groups'])} reference(s), {Path(path).stat().st_size:,} bytes."
        return {"ui": {"text": [text]}, "result": (references, filename)}


class UltimateLoadRefPacksReferences:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": (_reference_files(),)}}
    RETURN_TYPES = (SET_TYPE,)
    RETURN_NAMES = ("references",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = "Restore a complete reference set from one saved file. Connect directly to an encoder or inspector; original individual pack files are not needed."

    def load(self, filename):
        return (load_references(_references_path(filename)),)

    @classmethod
    def IS_CHANGED(cls, filename):
        path = _references_path(filename)
        if not path.exists():
            return "missing"
        stat = path.stat()
        return (stat.st_mtime_ns, stat.st_size)


class UltimateAddRefPack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"refpack": (PACK_TYPE,), "role": (list(ROLES),
                    {"tooltip": "character = person; item = object; subject = generic subject. These create subject definitions. motion/video require video references. H3 resolves Character/Item aliases to Subject IDs and Motion aliases to Video IDs. style = visual aesthetic, addressed as <Style N> by H3; reference = general-purpose pictures without prescribed semantics."})},
                "optional": {"references": (SET_TYPE,), "alias": ("STRING", {"default": "", "tooltip": "Optional unique name, e.g. Mai or The Coffeeshop. Use <Mai> in H3 shot prompts. Case-insensitive; omit angle brackets here. Native H3 names d, /d, scenetrans and cutoff are reserved. Stored in the workflow, not saved bundle files."})}}
    RETURN_TYPES = (SET_TYPE,)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    CATEGORY = CATEGORY

    DESCRIPTION = "Append saved or temporary references. Use role reference for general-purpose pictures: style, objects, lighting or any other use. They become <Picture N> without prescribed semantics. Character, Item and Motion have their own alias counters. Subject IDs are shared across subject, character and item groups and remain stable when more packs are appended."

    def add(self, refpack, role, role_id=0, references=None, alias=""):
        # Accept a stale role_id keyword from old API prompts for compatibility,
        # but never use it: all IDs exposed by this node are automatically assigned.
        return (add_pack(refpack,references,role,0,alias=alias),)


class UltimateMergeRefPackBundles:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {f"bundle_{i}": (SET_TYPE,) for i in (1, 2)},
            "optional": {f"bundle_{i}": (SET_TYPE,) for i in range(3, 65)},
        }

    RETURN_TYPES = (SET_TYPE,)
    RETURN_NAMES = ("references",)
    FUNCTION = "merge"
    CATEGORY = CATEGORY
    DESCRIPTION = "Merge bundles in input-slot order. More slots appear as you connect bundles (up to 64). Retains all groups and cached media, preserving the first bundle's IDs and remapping later collisions. Inspect the merged references for the final prompt tags."

    def merge(self, bundle_1, bundle_2, **kwargs):
        bundles = [bundle_1, bundle_2]
        for i in range(3, 65):
            bundle = kwargs.get(f"bundle_{i}")
            if bundle is not None:
                bundles.append(bundle)
        return (merge_bundles(bundles),)


class UltimateRefPacksPreviewText:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True})}}
    RETURN_TYPES = ("STRING",)
    FUNCTION = "show"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def show(self,text):
        return {"ui": {"text": [text]}, "result": (text,)}


CLASSES = []
NODE_CLASS_MAPPINGS = {c.__name__: c for c in CLASSES}
NODE_DISPLAY_NAME_MAPPINGS = {
    "UltimateMergeRefPackBundles": "Merge RefPack Bundles",
    "UltimateSaveRefPacksReferences": "Save RefPack Bundles",
    "UltimateLoadRefPacksReferences": "Load RefPack Bundles",
    "UltimateSaveRefPack": "Save RefPack",
    "UltimateLoadRefPack": "Load RefPack",
    "UltimateAddRefPack": "Add RefPack",
    "UltimateRefPacksPreviewText": "RefPack Preview Text",
}
