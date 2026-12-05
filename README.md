# Ultimate MiniMax RefPacks

H3-only custom nodes for ComfyUI. The package provides two workflows:

- `H3 Reference Pack Generator.json`
- `Scene to H3 Encoder.json`

It encodes image, video and audio references into MiniMax H3 RefPacks, organizes them into scenes, and supports both interactive node use and API workflows.

## Included nodes

- `H3 RefPack Generator`
- `Scene to H3 Encoder`
- `H3 Video Duration`
- `H3 Info and Prompt`

Flux/LTXV nodes and legacy workflows are not included.

## Installation

Place this folder in `ComfyUI/custom_nodes/Ultimate-Minimax-RefPacks/`, then install dependencies and restart ComfyUI:

```bash
python -m pip install -r custom_nodes/Ultimate-Minimax-RefPacks/requirements.txt
```

Refresh the browser with `Ctrl+F5` after restarting.

## Node mode: generate a RefPack

Open `H3 Reference Pack Generator.json`.

1. Connect the H3 image/video VAE to `VAE`.
2. Connect an H3 audio VAE to `Audio VAE` when needed.
3. Enter a name in `Pack Name`.
4. Use `ADD IMAGE`, `ADD VIDEO` or `ADD AUDIO` to select one or more files.
5. Check `SOURCE PREVIEW`, then click `SAVE REFPACK`.

Use `CLEAR / NEW REFPACK` to start over. Packs are stored in:

```text
models/refpacks/image/
models/refpacks/video/
models/refpacks/audio/
models/refpacks/scene/
```

Sidecars are created beside the tensors: GIF previews for image sets, videos and scenes; PNG previews for single images; and WAV previews for audio packs or scenes containing audio.

## Multi-reference images

One image RefPack may contain several images of the same subject. This is recommended for characters or objects with multiple views, poses or expressions:

```text
models/refpacks/image/clef.safetensors
models/refpacks/image/clef.gif
```

Add this RefPack once to the scene and assign it the `Character`, `Subject` or `Item` role. Do not create a separate RefPack for every view of the same subject.

## Node mode: build a scene

Open `Scene to H3 Encoder.json`, connect the H3 model, CLIP and VAE, then use `IMAGE`, `VIDEO`, `AUDIO` or `SCENE` to add RefPacks. Choose semantic roles such as `Subject`, `Character`, `Item`, `Outfit`, `Location`, `Reference`, `Style`, `Video` or `Motion`. Audio packs automatically use the `Audio` role.

Click scene items to insert their tags into the prompt. Drag items to reorder them, use the role button to change their role, or use `×` to remove them. Scene and generator selections are persisted in the workflow JSON.

`Vision Stride` reduces video frames sent to the vision encoder while preserving the complete video latent. A value of `5` is a good starting point for faster encoding.

## API mode

API workflows use the same nodes as interactive workflows. Populate the serialized manifest widgets in the workflow JSON sent to ComfyUI's `/prompt` endpoint instead of using the HTML pickers.

The `generator_manifest` widget expects:

```json
[
  {"source":"_generator_sources/abc123/person.png","kind":"image"},
  {"source":"_generator_sources/abc123/dance.mp4","kind":"video"},
  {"source":"_generator_sources/abc123/music.wav","kind":"audio"}
]
```

Source files must first be uploaded to the ComfyUI instance. Set `pack_name` to choose the output name; the node saves the RefPack when executed.

The `scene_manifest` widget expects an ordered array:

```json
[
  {"filename":"image/clef.safetensors","kind":"image","role":"character"},
  {"filename":"video/dance.safetensors","kind":"video","role":"motion"},
  {"filename":"audio/music.safetensors","kind":"audio","role":"audio"}
]
```

Use `UltimateH3RefPackGenerator` and `UltimateSceneToH3` in API workflows. The server applies the same role mapping, prompt tags, persistence format and H3 conditioning as node mode.

## Credit

This project would not have been possible without the original RefPack system and the work of its creator, BExplains. Ultimate MiniMax RefPacks preserves the core RefPack ideas while providing a focused MiniMax H3 implementation for ComfyUI and API workflows.
