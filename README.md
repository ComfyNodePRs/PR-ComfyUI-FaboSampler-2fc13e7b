# ComfyUI Fabo Sampler

A custom ComfyUI nodepack combining iterative reverse-Fibonacci multi-scheduler sampling with step-targeted spectral frequency detail refinement—designed for crisp micro-texture, natural skin and surface relief, and zero structural drift across Rectified Flow (Flux, Krea, SD3, Qwen) and SDXL/EDM models.

## Support the Project

If **ComfyUI Fabo Sampler** helps your local workflows, you can support ongoing development on Ko-fi:

[![Support SypherVos on Ko-fi](https://ko-fi.com)](https://ko-fi.com)

---

## Included Nodes

### 1. Fabo Sampler (Fibonacci Cascade)
Performs an initial 100% anchor pass (`Pass 0`) followed by up to four reverse-Fibonacci refinement sub-passes (`0.30` → `0.15` → `0.12` → `0.08` default denoise) across rotating samplers and schedulers.

* **Dual Capture Modes:**
  * `Pass 0 Anchor`: Captures phase-locked residual noise targets directly from Pass 0 for each refinement stage.
  * `Staircase Handoff`: Hands off residual trajectories sequentially from pass to pass.
* **SLERP Noise Blending (`noise_intensity`):** Spherical linear interpolation between captured residual trajectories and fresh Gaussian noise (`0.00` – `0.30`, default `0.05`) to preserve composition while refreshing micro-detail.
* **Contrast Stabilization & CFG Decay:** Prevents tonal drift and channel saturation across multi-pass cascades.
* **Dual Outputs:** Outputs both `final_latent` and `pass0_latent` for direct A/B comparison.

---

### 2. Frequency Detail Refiner (Step-Targeted)
A model patcher (`MODEL` → `MODEL`) that separates predicted latents into low, mid, and high spectral bands during exact targeted denoising steps—enhancing surface textures without altering anatomy, poses, or background layouts.

* **Built-In Preset Profiles (with Live UI Slider Sync):**
  * `Natural Portrait`: Gentle highlight/shadow edge balance with strong edge protection for natural skin pores, hair strands, and fabric weave.
  * `Intricate Armor / Texture`: Deep crevice relief and micro-harmonic grain for metal filigree, wood grain, stone, and fantasy armor.
  * `Architectural Crisp`: Clean mid- and high-frequency edge definition for interiors, stonework, and hard-surface geometry.
  * `Cymatic Filigree`: Adds subtle zero-mean standing-wave micro-texture across textured regions.
  * `Custom (Manual Sliders)`: Automatically selected whenever any slider is adjusted manually.
* **Split Highlight & Shadow Edge Controls:** Independently sculpts positive edge peaks (`highlight_edge_boost`) and negative edge troughs (`shadow_crevice_depth`).
* **Edge-Activity Protection (`edge_protection`):** Suppresses refinement in smooth low-variance regions (skin, clear skies, flat walls) while concentrating detail on existing textures.
* **Fabo Cascade Integration (`pass_filter` & `subpass_decay`):**
  * Filter execution across `all_passes`, `pass_0_only`, or `sub_passes_only`.
  * `subpass_decay` progressively scales down refinement strength across Pass 1 → Pass 4 in lockstep with reverse-Fibonacci denoise schedules.

---

## Installation

### Via ComfyUI Manager / Comfy Registry
Search for **ComfyUI Fabo Sampler** in ComfyUI Manager and click **Install**.

### Manual Installation
1. Navigate to your `ComfyUI/custom_nodes/` directory.
2. Clone this repository:
   ```bash
   git clone https://github.com/Syphervos/ComfyUI-FaboSampler.git
   ```
3. Restart ComfyUI. Both nodes appear under **`sampling/custom`**.

---

## Recommended Workflow Setup

1. Connect your `MODEL` output into **Frequency Detail Refiner (Step-Targeted)**.
2. Connect the patched `MODEL` into **Fabo Sampler (Fibonacci Cascade)**.
3. **For Portraits:** Set the Refiner preset to `Natural Portrait`, `pass_filter` to `sub_passes_only`, and `target_steps` to `1,2` so Pass 0 locks in clean anatomy and the Fibonacci sub-passes refine skin, hair, and fabric.
4. **For Detailed Scenes & Hard Surfaces:** Set the Refiner preset to `Intricate Armor / Texture` or `Architectural Crisp`, `pass_filter` to `all_passes`, and `target_steps` to `1,2,5,6,7`.
