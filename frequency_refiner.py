import torch
import torch.nn.functional as F

PRESET_CONFIGS = {
    "Natural Portrait": {
        "highlight_edge_boost": 0.14,
        "shadow_crevice_depth": 0.10,
        "mid_freq_boost": 0.03,
        "micro_harmonic_grain": 0.02,
        "harmonic_scale": 36.0,
        "edge_protection": 0.78,
        "sigma_taper": 0.65,
        "subpass_decay": 0.65,
    },
    "Intricate Armor / Texture": {
        "highlight_edge_boost": 0.24,
        "shadow_crevice_depth": 0.22,
        "mid_freq_boost": 0.07,
        "micro_harmonic_grain": 0.06,
        "harmonic_scale": 44.0,
        "edge_protection": 0.50,
        "sigma_taper": 0.50,
        "subpass_decay": 0.70,
    },
    "Architectural Crisp": {
        "highlight_edge_boost": 0.20,
        "shadow_crevice_depth": 0.18,
        "mid_freq_boost": 0.08,
        "micro_harmonic_grain": 0.01,
        "harmonic_scale": 24.0,
        "edge_protection": 0.60,
        "sigma_taper": 0.60,
        "subpass_decay": 0.65,
    },
    "Cymatic Filigree": {
        "highlight_edge_boost": 0.16,
        "shadow_crevice_depth": 0.14,
        "mid_freq_boost": 0.05,
        "micro_harmonic_grain": 0.11,
        "harmonic_scale": 28.0,
        "edge_protection": 0.35,
        "sigma_taper": 0.45,
        "subpass_decay": 0.75,
    },
}


class FrequencyDetailRefiner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "preset": (
                    [
                        "Custom (Manual Sliders)",
                        "Natural Portrait",
                        "Intricate Armor / Texture",
                        "Architectural Crisp",
                        "Cymatic Filigree",
                    ],
                ),
                "pass_filter": (
                    [
                        "all_passes",
                        "pass_0_only",
                        "sub_passes_only",
                    ],
                ),
                "target_steps": ("STRING", {"default": "5,6,7", "multiline": False}),
                "highlight_edge_boost": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.50, "step": 0.01}),
                "shadow_crevice_depth": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 0.50, "step": 0.01}),
                "mid_freq_boost": ("FLOAT", {"default": 0.04, "min": -0.20, "max": 0.30, "step": 0.01}),
                "micro_harmonic_grain": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.20, "step": 0.01}),
                "harmonic_scale": ("FLOAT", {"default": 32.0, "min": 8.0, "max": 96.0, "step": 2.0}),
                "edge_protection": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.05}),
                "sigma_taper": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.05}),
                "subpass_decay": ("FLOAT", {"default": 0.65, "min": 0.10, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch_model"
    CATEGORY = "sampling/custom"

    def _parse_steps(self, step_str):
        steps = set()
        for part in step_str.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                if a.strip().isdigit() and b.strip().isdigit():
                    steps.update(range(int(a.strip()), int(b.strip()) + 1))
            elif part.isdigit():
                steps.add(int(part))
        return steps

    def _spectral_refine(
        self,
        tensor,
        hi_boost,
        sh_boost,
        mid_boost,
        grain_strength,
        harmonic_scale,
        edge_prot,
        effective_scale,
    ):
        orig_dtype = tensor.dtype
        x = tensor.float()
        is_5d = x.ndim == 5
        if is_5d:
            b, c, t, h, w = x.shape
            x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        else:
            b, c, h, w = x.shape
            x_2d = x

        low_band = F.avg_pool2d(F.pad(x_2d, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        mid_band = F.avg_pool2d(F.pad(x_2d, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1) - low_band
        high_band = x_2d - (low_band + mid_band)

        high_pos = torch.clamp(high_band, min=0.0)
        high_neg = torch.clamp(high_band, max=0.0)
        sculpted_high = (high_pos * hi_boost) + (high_neg * sh_boost)

        activity = torch.abs(high_band).mean(dim=1, keepdim=True)
        act_norm = activity / (activity.amax(dim=(-2, -1), keepdim=True) + 1e-6)
        texture_mask = (1.0 - edge_prot) + (edge_prot * torch.clamp(act_norm * 3.0, 0.0, 1.0))

        micro_wave = 0.0
        if grain_strength > 0.0:
            yy = torch.linspace(-1.0, 1.0, h, device=x.device)
            xx = torch.linspace(-1.0, 1.0, w, device=x.device)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            w1 = torch.cos(harmonic_scale * 3.14159 * gx) * torch.cos((harmonic_scale * 1.618) * 3.14159 * gy)
            w2 = torch.cos((harmonic_scale * 1.618) * 3.14159 * gx) * torch.cos(harmonic_scale * 3.14159 * gy)
            raw = w1 - w2
            raw = (raw - raw.mean()) / (raw.std() + 1e-6)
            micro_wave = raw.view(1, 1, h, w) * (high_band.std(dim=(-2, -1), keepdim=True) + 1e-5) * grain_strength

        detail_delta = (sculpted_high + (mid_band * mid_boost) + micro_wave) * texture_mask * effective_scale
        refined = x_2d + detail_delta

        if is_5d:
            refined = refined.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)

        return refined.to(dtype=orig_dtype)

    def patch_model(
        self,
        model,
        preset,
        pass_filter,
        target_steps,
        highlight_edge_boost,
        shadow_crevice_depth,
        mid_freq_boost,
        micro_harmonic_grain,
        harmonic_scale,
        edge_protection,
        sigma_taper,
        subpass_decay,
    ):
        active_steps = self._parse_steps(target_steps)
        if not active_steps:
            return (model,)

        if preset in PRESET_CONFIGS:
            cfg = PRESET_CONFIGS[preset]
            hi_b = cfg["highlight_edge_boost"]
            sh_b = cfg["shadow_crevice_depth"]
            mid_b = cfg["mid_freq_boost"]
            grain_s = cfg["micro_harmonic_grain"]
            h_scale = cfg["harmonic_scale"]
            e_prot = cfg["edge_protection"]
            s_taper = cfg["sigma_taper"]
            sp_decay = cfg["subpass_decay"]
        else:
            hi_b = highlight_edge_boost
            sh_b = shadow_crevice_depth
            mid_b = mid_freq_boost
            grain_s = micro_harmonic_grain
            h_scale = harmonic_scale
            e_prot = edge_protection
            s_taper = sigma_taper
            sp_decay = subpass_decay

        if hi_b == 0.0 and sh_b == 0.0 and mid_b == 0.0 and grain_s == 0.0:
            return (model,)

        model_clone = model.clone()
        model_sampling = model_clone.get_model_object("model_sampling")
        existing_wrapper = model_clone.model_options.get("model_function_wrapper", None)

        state = {
            "step": 0,
            "last_sigma": None,
            "pass_peak_sigma": None,
            "pass_index": 0,
        }

        def unet_refiner_wrapper(apply_model, args):
            input_x = args["input"]
            timestep = args["timestep"]
            c = args["c"]

            if existing_wrapper is not None:
                model_out = existing_wrapper(apply_model, args)
            else:
                model_out = apply_model(input_x, timestep, **c)

            try:
                current_sigma = float(model_sampling.sigma(timestep).flatten()[0].item())
            except Exception:
                current_sigma = float(timestep.flatten()[0].item()) if torch.is_tensor(timestep) else float(timestep)

            if state["last_sigma"] is None:
                state["step"] = 0
                state["pass_index"] = 0
                state["pass_peak_sigma"] = max(current_sigma, 1e-5)
            elif current_sigma > state["last_sigma"] + 1e-5:
                state["step"] = 0
                state["pass_peak_sigma"] = max(current_sigma, 1e-5)
                if current_sigma >= 0.85:
                    state["pass_index"] = 0
                else:
                    state["pass_index"] += 1

            state["last_sigma"] = current_sigma
            state["step"] += 1

            current_step = state["step"]
            current_pass = state["pass_index"]

            pass_allowed = (
                pass_filter == "all_passes"
                or (pass_filter == "pass_0_only" and current_pass == 0)
                or (pass_filter == "sub_passes_only" and current_pass > 0)
            )

            if pass_allowed and current_step in active_steps:
                sigma_ratio = min(max(current_sigma / state["pass_peak_sigma"], 0.0), 1.0)
                taper_factor = (1.0 - s_taper) + (s_taper * (0.35 + 0.65 * sigma_ratio))
                cascade_multiplier = (sp_decay ** current_pass) if current_pass > 0 else 1.0
                effective_scale = taper_factor * cascade_multiplier

                print(
                    f"[FrequencyDetailRefiner | {preset} | Pass {current_pass}] "
                    f"Step {current_step} (sigma {current_sigma:.3f}, scale {effective_scale:.2f})"
                )
                return self._spectral_refine(
                    tensor=model_out,
                    hi_boost=hi_b,
                    sh_boost=sh_b,
                    mid_boost=mid_b,
                    grain_strength=grain_s,
                    harmonic_scale=h_scale,
                    edge_prot=e_prot,
                    effective_scale=effective_scale,
                )

            return model_out

        model_clone.set_model_unet_function_wrapper(unet_refiner_wrapper)
        return (model_clone,)


NODE_CLASS_MAPPINGS = {
    "FrequencyDetailRefiner": FrequencyDetailRefiner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FrequencyDetailRefiner": "Frequency Detail Refiner (Step-Targeted)",
}