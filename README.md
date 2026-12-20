<p align="center">
  <img src=".github/banner.jpg" alt="Ideogram for Forge Neo banner"/>
</p>

# 🅸 Ideogram for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.3.1-brightgreen)](https://github.com/eduardoabreu81/ideogram-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate with **[Ideogram 4](https://github.com/ideogram-oss/ideogram4)** and edit with **[Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)** inside Forge Neo, with the checkpoint list, the preset and the Generate button you already know: text-to-image with Ideogram's typography, JSON captions with boxes and palettes, instruction edits of one picture or several, and Ideogram's own guidance, schedules and Magic Prompt - running natively on Forge's memory management, samplers, Hires. fix and LoRA path.

<p align="center"><img src=".github/images/text-to-image.jpg" alt="A street photo, a wristwatch, a chalkboard menu, a dune landscape and a four-panel comic made with Ideogram 4.6" width="900"></p>
<p align="center"><sub>Ideogram 4.6 in Forge Neo, 12 steps, about 12 seconds each on an A40 - more in the <a href="https://github.com/eduardoabreu81/ideogram-forge-neo/wiki">Wiki</a></sub></p>

This is an unofficial community project, not affiliated with, sponsored by or endorsed by Ideogram.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch) or **reForge**. On another version it stays disabled and tells you so in the console - the WebUI itself keeps working as usual. On reForge it adds what reForge's own Ideogram lacks: see [reForge](#-reforge). With another Ideogram extension installed it also steps aside: install one or the other.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Ideogram 4's Guidance](#-ideogram-4s-guidance)
- [Editing with Ideogram 4.6](#%EF%B8%8F-editing-with-ideogram-46)
- [Magic Prompt](#-magic-prompt)
- [JSON Captions](#-json-captions)
- [Settings](#-settings)
- [Wiki](#-wiki)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.3.1 - Off reForge's Verified List

- **Off reForge's list of verified scripts** - the extension no longer adds itself to it, so reForge decides which scripts it has verified. reForge's notice about scripts not verified with a model family may name this extension again

### v0.3.0 - reForge, And Edits With Any Seed

- **Runs on reForge** - on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Panchovix, Gradio 6) the extension adds what its own Ideogram lacks. For Ideogram 4: Ideogram's guidance, schedules, latent statistics and Magic Prompt. For Ideogram 4 and 4.6: JSON captions with `#` colours, which reForge cuts as prompt comments, and LoRAs per box
- **Edits no longer ignored** - with Ideogram 4.6, editing a picture with the seed and size that made it changed little or nothing. Any seed works now, on both. Edits with the same seed and settings as before come out different; text-to-image pictures stay the same
- **Finds models in linked folders** - Ideogram 4's unconditional model and the Magic Prompt LoRA were missed when their folder was a link to another place, so the negative prompt ran instead and colours came out too strong
- **Schedules follow the picture's size again** - since Forge Neo's update of December 13, 2026, the Ideogram schedules ran as for 1024x1024 at every size

Full version history: [Changelog](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🧠 One Native Model, Two Versions

- The Ideogram DiT - 34 single-stream blocks, 9.3B parameters, the Qwen3-VL 8B text encoder and the FLUX.2 autoencoder Forge Neo already has - ported from Ideogram's inference code and tested against it, number for number, on CPU
- **Ideogram 4** (text-to-image) and **Ideogram 4.6 dev** (text-to-image and editing) are recognized from the file itself
- bf16, fp8 scaled, **INT8 ConvRot**, **NVFP4** and **GGUF** files in ComfyUI's key layout, and the diffusers layout (separate `to_q`, `to_k`, `to_v`)
- **float16 for RTX 20 and older**: the residual stream stays in float32 and every branch runs scaled where its output norm undoes the scale, so the result is the bf16 one up to rounding and nothing overflows float16
- The text encoder reads the 13 hidden layers Ideogram reads, **without** the final norm Forge's Qwen3-VL applies to its last layer (ComfyUI builds it the same way)
- Ideogram's own latent statistics over the stock `flux2-vae.safetensors`: without them pictures come out grainy

<p align="center"><img src=".github/images/portraits.jpg" alt="Six portraits made with Ideogram 4.6: a fashion editorial, a beauty close-up, a magazine cover, a cafe scene, an anime illustration and a woman on a pier" width="900"></p>
<p align="center"><sub>Portraits with Ideogram 4.6 - prompts in <a href="https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Examples#portraits">Examples</a></sub></p>

### 🎚️ Ideogram's Schedules and Presets

- Schedule types **Ideogram 4 Default**, **Ideogram 4 Turbo**, **Ideogram 4 Quality** and **Ideogram 4.6**: Ideogram's logit-normal schedules, which follow the picture's size, Hires. fix pass included
- Every other Schedule type runs on Forge's flow schedule with a shift that follows the same size rule
- An **Ideogram** UI preset (**ideogram** on an older Forge Neo) with Ideogram 4's defaults; selecting an Ideogram 4.6 checkpoint switches Steps, CFG and Schedule type to its own (and back)

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads Ideogram 4 and 4.6 itself on ComfyUI's code. There the extension adds only what reForge lacks, without changing any reForge file.

**Ideogram 4**

- **[Ideogram's guidance](#-ideogram-4s-guidance)** - the unconditional model, or ostris' LoRA, and the polish steps. reForge alone runs the negative prompt
- **[Its schedules](#%EF%B8%8F-ideograms-schedules-and-presets)**, which follow the picture's size, and Ideogram's 20 steps and CFG 7 under **Family defaults**
- **Ideogram's own latent statistics**, for clean pictures with the right colours
- **[Magic Prompt](#-magic-prompt)** - reForge's **Prompt enhancer** button, which it offers for Ideogram 4.6 only. Set **Max tokens** to 2048: a caption is often longer than the 512 it starts with

**Ideogram 4 and 4.6**

- **[JSON captions](#-json-captions)** with `#` colours - reForge always reads `#` as the start of a prompt comment, which cuts the caption there. The extension gives the model the caption as you wrote it, checked and in Ideogram's order
- **[LoRAs per box](#-loras-per-box)**, and LoRAs made with diffusers or ai-toolkit (`transformer.` names)
- **[Edits with any seed](#%EF%B8%8F-editing-with-ideogram-46)**. reForge edits with Ideogram 4.6 itself: put the pictures in its **Reference images** field

<p align="center"><img src=".github/images/reforge.jpg" alt="Five pictures from reForge: a burger poster that came out gray with the words Image blocked; the same poster with its BOOM BURGER title and red background; a photo of a woman in a black top; a detailed pirate bakery poster; and a toucan beside a sloth made of colourful yarn" width="900"></p>
<p align="center"><sub>reForge, Ideogram 4 INT8, 20 steps, CFG 7. From the left: a JSON caption with <code>#</code> colours without the extension and with it; "poster for a pirate themed bakery called CAPTAIN CRUMB" as it is and after Magic Prompt; a yarn-art LoRA kept in the sloth's box</sub></p>

The options are under **Settings → Ideogram**. Pick `flux2-vae.safetensors` under **SD VAE**.

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/ideogram-forge-neo`
4. Click **Install** and restart the WebUI; the console says `[Ideogram] native backend ... enabled` (`[Ideogram] reForge: ...` on reForge)
5. Download the models (Ideogram's repositories are gated: accept the license on the model page first)

| What | File | Folder |
| :--- | :--- | :--- |
| Ideogram 4 | `ideogram4_int8_convrot.safetensors` (or `_fp8_scaled`, `_nvfp4_mixed`) from [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4), or `ideogram4-Q4_0.gguf` from leejet/ideogram-4-GGUF | `models/Stable-diffusion` |
| Ideogram 4.6 dev | `ideogram_4.6_int8_convrot.safetensors` or `ideogram_4.6_bf16.safetensors` from [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) | `models/Stable-diffusion` |
| Text encoder, both | `qwen3vl_8b_fp8_scaled.safetensors` (Comfy-Org/Ideogram-4) or `qwen3vl_8b_int8_convrot` / `qwen3vl_8b_bf16` (Ideogram-4.6-dev-Comfy) | `models/text_encoder` |
| Autoencoder, both | `flux2-vae.safetensors` from either repository | `models/VAE` |
| Ideogram 4's unconditional model (optional) | `ideogram4_unconditional_int8_convrot.safetensors` (or `_fp8_scaled`, `_nvfp4_mixed`) from Comfy-Org/Ideogram-4, or `ideogram4_uncond-Q4_0.gguf` from [leejet/ideogram-4-GGUF](https://huggingface.co/leejet/ideogram-4-GGUF) | `models/Stable-diffusion` |
| ...or its light stand-in (optional) | `ideogram_4_unconditional_lora_r16.safetensors` from [ostris/ideogram_4_unconditional_lora](https://huggingface.co/ostris/ideogram_4_unconditional_lora) | `models/Lora` |
| Magic Prompt (optional) | `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` from Ideogram-4.6-dev-Comfy (`loras`), or `ideogram46_magic_prompt_bf16.safetensors` from the public copy [AI-Joe-git/Ideogram-4.6-dev-ComfyUI-INT8](https://huggingface.co/AI-Joe-git/Ideogram-4.6-dev-ComfyUI-INT8) (no sign-in) | `models/Lora` |

6. Select the diffusion model as the **Checkpoint**, and the text encoder and the autoencoder under **VAE / Text Encoder**, then the **Ideogram** UI preset (**ideogram** on an older Forge Neo). On reForge, pick the checkpoint and the **SD VAE**, with **Text Encoder** on **Automatic**

> [!Note]
> Tested on an NVIDIA A40 (48 GB) with Forge Neo 2.33.1 and the INT8 ConvRot files: Ideogram 4 and 4.6 text-to-image, edits, ImageStitch, Magic Prompt, LoRAs per box, and the float16 path for RTX 20 cards (simulated on the A40). Every feature, with pictures and times, is in the **[Wiki](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki)**.

---

## ⚙️ Recommended Settings

| Model | Steps | CFG | Sampler | Schedule type |
| :--- | :--- | :--- | :--- | :--- |
| Ideogram 4, default | 20 | 7 | Euler | Ideogram 4 Default |
| Ideogram 4, fast | 12 | 7 | Euler | Ideogram 4 Turbo |
| Ideogram 4, best | 48 | 7 | Euler | Ideogram 4 Quality |
| Ideogram 4.6 dev (generation and edits) | 12 | 1 | Euler | Ideogram 4.6 |

- Sizes from 256 to 2048 per side for Ideogram 4 and up to 4096 x 4096 pixels for Ideogram 4.6, multiples of 16, aspect ratios up to 6:1
- Ideogram 4.6 runs without guidance and needs no negative prompt
- Prompt emphasis such as `(word:1.2)` is not applied
- Ideogram 4 wants a JSON caption, which [Magic Prompt](#-magic-prompt) writes from a short prompt. From plain text it sometimes adds meaningless lettering, or a grey "Image blocked by safety filter" picture, most often with people: use Ideogram 4.6 for those

---

## 🧭 Ideogram 4's Guidance

Ideogram 4's pipeline does not run the negative prompt. Its guidance is `7 × prompt + (1 − 7) × unconditional`, where the unconditional prediction comes from a **second model that sees the picture alone** - no text at all - and the last steps run at **guidance 3** ("polish" steps: 1 of 12, 2 of 20, 3 of 48).

<p align="center"><img src=".github/images/guidance.jpg" alt="The BLUE HARBOR poster with Ideogram 4 at CFG 1, with the negative prompt pass, with the unconditional model and with ostris' unconditional LoRA" width="900"></p>
<p align="center"><sub>Ideogram 4: without guidance the small text breaks; with the unconditional model or ostris' LoRA it is clean</sub></p>

With **[Ideogram 4] Ideogram's guidance** on (the default), the extension does the same:

- with **the unconditional model** in a checkpoint folder, it is loaded next to the main one and Forge's memory management keeps both for the sampling - the reference, and about 9.5 GB more in INT8
- with **ostris' unconditional LoRA** instead (109 MB), the conditional model takes it for the unconditional pass only: light, close to the full model
- with neither, the negative prompt runs as usual

Your LoRAs reach the unconditional model too, so a style LoRA does not take over the whole scene or burn the colours - the guidance would otherwise multiply its effect about 7 times. A LoRA kept in a box stays in its box there as well.

The polish steps apply whenever CFG is above 3. **Settings → Extensions → Ideogram** picks the file (Automatic takes the full model when there is one), the LoRA's strength, the polish guidance and the number of polish steps.

---

## ✏️ Editing with Ideogram 4.6

Ideogram 4.6 dev edits a picture, or combines several, as the prompt says.

<p align="center"><img src=".github/images/portrait-edits.jpg" alt="A woman in a red dress edited to an emerald dress, platinum hair and a summer night, and a close-up portrait with glasses and earrings added" width="900"></p>
<p align="center"><sub>One instruction per edit; everything the instruction does not name stays - <a href="https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Editing">Editing</a></sub></p>

- **Edit one picture**: put it in **img2img**, set **Denoising strength** to 1 and describe the change (and what to keep). The edit is made at the picture's own size on the model's 32-pixel grid, as Ideogram's pipeline makes it, and brought back to the picture's size
- **Any seed works**, also the one that made the picture. With the same seed and size, an edit used to start from the very noise its picture grew from, and the model ignored the instruction, whole or in part. The extension now shuffles the starting noise of every edit; the same seed and pictures still give the same edit

<p align="center"><img src=".github/images/edit-same-seed.jpg" alt="A couple running in a rainy street at night; the edit to snow before, unchanged; and the edit now, with snow on the street" width="900"></p>
<p align="center"><sub>"Turn the rainy night into a snowy winter morning...", with the seed that made the picture: the picture, the edit before version 0.3.0, and the edit now</sub></p>

- **Go on editing**: send the result back to img2img and describe the next change; Snapback keeps the untouched pixels from drifting
- **Combine pictures**: enable **ImageStitch** and add them; the prompt calls them "image 1", "image 2", in order (the img2img picture first). Each keeps its own size on the grid, up to 4096 x 4096 pixels, and all together take at most 20480 tokens (one per 32 x 32 pixels)
- **Snapback**, which Ideogram's pipeline runs after every edit: what the edit changed is blended in over a feathered edge, matched in shade, and every other pixel comes back from the original. Turn it off for an edit that restyles the whole picture. With the stand-alone [Snapback](https://github.com/aoleg/sd-forge-neo-Snapback) extension installed, it does the work and this extension answers its questions
- **[Ideogram 4.6] Enable Reference** off makes img2img plain image-to-image

<p align="center"><img src=".github/images/references.jpg" alt="A wristwatch placed on dunes, a street photo turned into a comic panel, and a portrait placed on the dunes, each from two pictures" width="900"></p>
<p align="center"><sub>Two pictures in, one out: "image 1" and "image 2" in the prompt - <a href="https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Reference-Pictures">Reference Pictures</a></sub></p>

---

## ✨ Magic Prompt

Ideogram's models were trained on JSON captions. **✨ Magic Prompt**, in the **Ideogram** accordion of txt2img and img2img, turns your prompt into one, with Ideogram 4.6's Magic Prompt LoRA on the Qwen3-VL text encoder that is already loaded - no API key, no second model, nothing sent anywhere.

<p align="center"><img src=".github/images/magic-prompt.jpg" alt="Short prompts generated as they are and after Magic Prompt: a cat astronaut under a GOOD MORNING, SPACE sign, a Grand Canyon poster and a bakery at night" width="900"></p>
<p align="center"><sub>The short prompt as it is, then Magic Prompt's caption, and Another version - <a href="https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Magic-Prompt">Magic Prompt</a></sub></p>

- **txt2img**: your prompt and the picture's aspect ratio become a structured brief, then the caption, the two steps the LoRA was trained on
- **img2img with Ideogram 4.6**: the LoRA looks at the picture (and ImageStitch's) and writes the edit's instruction caption
- The seed box drives it: the same seed gives the same caption; -1 picks a new one
- The caption replaces the prompt, so you can read it and change it before you generate
- **🎲 Another version** writes a new caption from your original prompt, with a new seed; **↩ Restore original** puts your prompt back as it was
- With **Regional Boxes**, run Magic Prompt first and draw the boxes after: a new caption comes without boxes (Restore original brings back a prompt that had them)
- Works for Ideogram 4 too: its captions are the same format

---

## 🧾 JSON Captions

<p align="center"><img src=".github/images/json-caption.jpg" alt="A poster and a comic strip with the boxes of their JSON captions drawn over them" width="900"></p>
<p align="center"><sub>Each title, object and speech bubble lands in its box</sub></p>

A prompt that is a JSON caption is put in the form the model was trained on before it is encoded: keys in Ideogram's order, colours as upper-case `#RRGGBB`, boxes as whole numbers on the 0 to 1000 grid, minified. What Ideogram's own caption verifier still finds wrong is listed in the console. Text after the JSON (a LoRA's trigger words) is kept after it.

```json
{"high_level_description":"A poster with a red title","style_description":{"aesthetics":"clean","lighting":"even studio light","medium":"graphic design","art_style":"flat vector","color_palette":["#FFFFFF","#D23A2F"]},"compositional_deconstruction":{"background":"a white paper background","elements":[{"type":"text","bbox":[200,150,400,850],"text":"HELLO","desc":"bold red sans-serif title"}]}}
```

Edits with Ideogram 4.6 also read an `instruction_caption` (the format Magic Prompt writes for edits).

### 🎯 LoRAs per Box

<p align="center"><img src=".github/images/regional-lora.jpg" alt="A cat and a dog with no LoRA, a yarn-art LoRA in the cat's box, in the dog's box, and on the whole picture" width="900"></p>
<p align="center"><sub>Ideogram 4 with a yarn-art LoRA: in one box, the other, or everywhere</sub></p>

A `<lora:...>` tag written inside one element of a JSON caption - in its `desc` - acts only inside that element's `bbox`, and on that element's own words; a tag anywhere else (the description, the background, after the caption) acts on the whole picture as usual.

```json
{"high_level_description":"Two women on a sofa","compositional_deconstruction":{"background":"a living room","elements":[{"type":"obj","bbox":[100,0,1000,500],"desc":"a woman in anime style <lora:anime_style:0.9>"},{"type":"obj","bbox":[100,500,1000,1000],"desc":"a photographed woman"}]}}
```

- Plain LoRAs (`lora_A` / `lora_B` or `lora_down` / `lora_up`) of the DiT's layers; other kinds (LoCon, DoRA) and the layers with no picture tokens (the time modulation) stay global, and the console says so
- An element with a LoRA and no `bbox` keeps the LoRA global
- Works in Ideogram 4's unconditional pass and with Ideogram 4.6's reference pictures (which never take a regional LoRA)
- Regional Boxes' **+ LoRA** button next to a box puts the tag in the right place
- **[Ideogram] Regional LoRA** under Settings turns it off; the infotext records which LoRA was kept in which box

### 🔲 Boxes Drawn with the Mouse

<p align="center"><img src=".github/images/ui-accordion-and-boxes.jpg" alt="The Ideogram accordion with Magic Prompt, Another version and Restore original, and the Regional Boxes panel in Ideogram format with three boxes" width="560"></p>

[Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) 0.7.0 or newer writes this caption for you: draw a box for each thing or text, describe it, and **Write to prompt** turns the boxes into the caption's elements with their `bbox`. **Read from prompt** loads a caption back - also one Magic Prompt wrote, whose elements come without boxes for you to place.

---

## 🔧 Settings

Under **Settings → Extensions → Ideogram**:

| Setting | Default | What it does |
| :--- | :--- | :--- |
| [Ideogram 4.6] Enable Reference | on | the img2img picture and ImageStitch's are pictures to edit; off: plain img2img |
| [Ideogram 4.6] Edit at the picture's own size | on | edits at the edited picture's size on the 32-pixel grid |
| [Ideogram 4.6] ImageStitch pictures at their own size | on | off: Forge's Maximum Side Length for Reference Images |
| [Ideogram 4] Ideogram's guidance | on | the unconditional pass on the picture alone, with the unconditional weights |
| [Ideogram 4] Unconditional weights | Automatic | the unconditional model or LoRA to use |
| [Ideogram 4] The prompt's LoRAs in the unconditional model too | on | off: as diffusers runs it, LoRAs act in the main pass only |
| [Ideogram 4] Polish steps / guidance / count | on, 3, auto | the last steps at a lower guidance |
| [Ideogram 4.6] Its own sampling settings | on | 12 steps, CFG 1, Ideogram 4.6 when a 4.6 checkpoint is selected |
| [Ideogram 4.6] Snapback, threshold, blur, feather, shade match | on, 15, 8, 60, on | Ideogram's snapback after an edit |
| [Ideogram] Regional LoRA | on | a LoRA tagged in an element acts only in its box |
| [Ideogram] Check JSON captions | on | key order and Ideogram's verifier |
| [Ideogram] Magic Prompt temperature / maximum length | 0.7, 2048 | the LoRA's sampling |

---

## 📚 Wiki

The **[Wiki](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki)** shows every feature with pictures, prompts and times:

| | |
| :--- | :--- |
| Start | [Getting Started](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Getting-Started) · [Models and Files](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Models-and-Files) · [Ideogram 4 or 4.6](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Ideogram-4-or-4.6) |
| Make | [Writing Prompts and JSON Captions](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Writing-Prompts-and-JSON-Captions) · [Magic Prompt](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Magic-Prompt) · [Text Rendering](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Text-Rendering) · [Layout with Boxes](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Layout-with-Boxes) · [Sizes and Aspect Ratios](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Sizes-and-Aspect-Ratios) |
| Edit | [Editing](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Editing) · [Reference Pictures](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Reference-Pictures) |
| Tune | [Guidance and Schedules](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Guidance-and-Schedules) · [LoRAs](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/LoRAs) · [LoRAs per Box](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/LoRAs-per-Box) |
| Reference | [Settings](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Settings) · [Performance and Memory](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Performance-and-Memory) · [API](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/API) · [Troubleshooting](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Troubleshooting) · [Technical Details](https://github.com/eduardoabreu81/ideogram-forge-neo/wiki/Technical-Details) |

---

## 📄 Credits

- **[Ideogram](https://github.com/ideogram-oss)** - the weights of [Ideogram 4](https://github.com/ideogram-oss/ideogram4) and [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), each under its own license, and the inference code (Apache-2.0) the DiT, schedules, guidance, references, snapback, caption verifier and Magic Prompt prompting are ported from
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** by Comfy-Org - the key layout of the Comfy files and the Magic Prompt node's prompting (GPL-3.0)
- **[ostris](https://huggingface.co/ostris/ideogram_4_unconditional_lora)** - the unconditional LoRA
- **[SillySilk](https://github.com/SillySilk/Forge-Neo-Silk-Custom)** - MOSS Regional LoRA, the approach the LoRAs per box follow
- **[aoleg](https://github.com/aoleg/forge-neo-ideogram)** - the first native Ideogram extension for Forge Neo, and Snapback's interface this one answers
- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02

The model weights are not part of this extension. **Ideogram 4** is under the Ideogram Non-Commercial Model Agreement; **Ideogram 4.6 dev** under the Ideogram 4.6 Non-Commercial agreement, which allows non-commercial use and commercial use under US$1M of yearly revenue (including affiliates), but not offering the model as a service. Read each license before you use the models or what they make.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE). The code ported from Ideogram's inference code is under the Apache License 2.0 ([LICENSE-APACHE](LICENSE-APACHE)); see [NOTICE](NOTICE).

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/ideogram-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/ideogram-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
