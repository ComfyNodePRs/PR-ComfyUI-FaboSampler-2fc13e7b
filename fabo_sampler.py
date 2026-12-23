import torch
import comfy.samplers
import comfy.sample
import comfy.model_sampling


def slerp_noise(cached_noise: torch.Tensor, fresh_noise: torch.Tensor, intensity: float) -> torch.Tensor:
    """Spherical linear interpolation between captured residual noise and fresh Gaussian noise."""
    if intensity >= 0.9999:
        return cached_noise
    if intensity <= 0.0001:
        return fresh_noise

    flat_a = cached_noise.flatten()
    flat_b = fresh_noise.flatten()

    norm_a = torch.norm(flat_a)
    norm_b = torch.norm(flat_b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return intensity * cached_noise + (1.0 - intensity) * fresh_noise

    unit_a = flat_a / norm_a
    unit_b = flat_b / norm_b

    dot = torch.clamp(torch.dot(unit_a, unit_b), -0.9995, 0.9995)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    if sin_omega.abs() < 1e-5:
        blended = intensity * flat_a + (1.0 - intensity) * flat_b
    else:
        w_a = torch.sin(intensity * omega) / sin_omega
        w_b = torch.sin((1.0 - intensity) * omega) / sin_omega
        target_norm = intensity * norm_a + (1.0 - intensity) * norm_b
        blended = (w_a * unit_a + w_b * unit_b) * target_norm

    return blended.view_as(cached_noise)


def stabilize_latent_contrast(
    current: torch.Tensor, reference: torch.Tensor, strength: float, flow: bool = False
) -> torch.Tensor:
    """Anchors tonal balance gently without scrambling multi-channel Flow latent ratios."""
    if strength <= 0.0001:
        return current

    dims = tuple(range(2, current.ndim))
    ref_mean = reference.mean(dim=dims, keepdim=True)
    cur_mean = current.mean(dim=dims, keepdim=True)

    if flow:
        matched = current - cur_mean + ref_mean
        return torch.lerp(current, matched, strength * 0.5)

    ref_std = reference.std(dim=dims, keepdim=True).clamp(min=1e-5)
    cur_std = current.std(dim=dims, keepdim=True).clamp(min=1e-5)
    normalized = (current - cur_mean) / cur_std
    matched = normalized * ref_std + ref_mean
    return torch.lerp(current, matched, strength)


def is_flow_model(model) -> bool:
    """Detects Rectified Flow / Flow-Matching models (Flux, Krea, SD3, Qwen, AuraFlow)."""
    ms = model.get_model_object("model_sampling")
    if isinstance(ms, comfy.model_sampling.CONST):
        return True
    class_name = ms.__class__.__name__.lower()
    return any(tag in class_name for tag in ("flow", "const", "flux", "sd3", "auraflow"))


def extract_residual_noise(
    x_t: torch.Tensor,
    denoised: torch.Tensor,
    sigma: float,
    flow: bool,
    init_noise: torch.Tensor = None,
) -> torch.Tensor:
    """Returns the clean phase-locked Gaussian tensor without sigma-division artifacts."""
    if init_noise is not None:
        return init_noise.clone()
    return torch.randn_like(x_t)


def get_sliced_sigmas(
    model, scheduler: str, total_steps: int, denoise: float, flow: bool = True
) -> torch.Tensor:
    """Computes true proportional sigmas for both Rectified Flow and EDM/SDXL schedules."""
    if denoise >= 0.999:
        return comfy.samplers.calculate_sigmas(
            model.get_model_object("model_sampling"), scheduler, total_steps
        ).cpu()

    if flow:
        raw = comfy.samplers.calculate_sigmas(
            model.get_model_object("model_sampling"), scheduler, total_steps
        ).cpu()
        return raw * float(denoise)

    # For SDXL / EDM models, slice the true tail of the curved sigma schedule
    expanded_steps = max(2, int(round(total_steps / max(denoise, 0.01))))
    full_sigmas = comfy.samplers.calculate_sigmas(
        model.get_model_object("model_sampling"), scheduler, expanded_steps
    ).cpu()
    slice_start = max(0, len(full_sigmas) - (total_steps + 1))
    return full_sigmas[slice_start:]


def _spacer(title: str):
    """Creates a clean visual divider row compatible with both Nodes 2.0 and Classic UI."""
    return ([f"──────── {title} ────────"], {"default": f"──────── {title} ────────"})


class FaboSampler:
    @classmethod
    def INPUT_TYPES(cls):
        sampler_list = comfy.samplers.KSampler.SAMPLERS
        scheduler_list = comfy.samplers.KSampler.SCHEDULERS

        def pick_sampler(preferred: str, fallback: str = "euler") -> str:
            return preferred if preferred in sampler_list else fallback

        def pick_scheduler(preferred: str, fallback: str = "simple") -> str:
            return preferred if preferred in scheduler_list else fallback

        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 8, "min": 2, "max": 200}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "base_sampler": (sampler_list, {"default": pick_sampler("euler")}),
                "base_scheduler": (scheduler_list, {"default": pick_scheduler("simple")}),
                "capture_mode": (["Pass 0 Anchor", "Staircase Handoff"], {"default": "Pass 0 Anchor"}),
                # --- Pass 1 ---
                "── PASS 1 ──": _spacer("PASS 1"),
                "pass1_sampler": (sampler_list, {"default": pick_sampler("dpmpp_2m")}),
                "pass1_scheduler": (scheduler_list, {"default": pick_scheduler("sgm_uniform")}),
                "pass1_denoise": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 0.99, "step": 0.01}),
                # --- Pass 2 ---
                "── PASS 2 ──": _spacer("PASS 2"),
                "pass2_sampler": (sampler_list, {"default": pick_sampler("heun")}),
                "pass2_scheduler": (scheduler_list, {"default": pick_scheduler("karras")}),
                "pass2_denoise": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.99, "step": 0.01}),
                # --- Pass 3 ---
                "── PASS 3 ──": _spacer("PASS 3"),
                "pass3_sampler": (sampler_list, {"default": pick_sampler("er_sde")}),
                "pass3_scheduler": (scheduler_list, {"default": pick_scheduler("simple")}),
                "pass3_denoise": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 0.99, "step": 0.01}),
                # --- Pass 4 ---
                "── PASS 4 ──": _spacer("PASS 4"),
                "pass4_sampler": (sampler_list, {"default": pick_sampler("euler")}),
                "pass4_scheduler": (scheduler_list, {"default": pick_scheduler("simple")}),
                "pass4_denoise": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.99, "step": 0.01}),
                # --- Cascade Controls ---
                "── CONTROLS ──": _spacer("CASCADE CONTROLS"),
                "noise_intensity": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.30, "step": 0.01}),
                "cfg_decay": ("FLOAT", {"default": 1.00, "min": 0.50, "max": 1.0, "step": 0.05}),
                "contrast_stabilizer": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.05}),
                "proportional_steps": ("BOOLEAN", {"default": True}),
                "min_subpass_steps": ("INT", {"default": 2, "min": 1, "max": 50}),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("final_latent", "pass0_latent")
    FUNCTION = "sample"
    CATEGORY = "sampling/custom"

    def sample(
        self,
        model,
        positive,
        negative,
        latent_image,
        seed,
        steps,
        cfg,
        base_sampler,
        base_scheduler,
        capture_mode,
        pass1_sampler,
        pass1_scheduler,
        pass1_denoise,
        pass2_sampler,
        pass2_scheduler,
        pass2_denoise,
        pass3_sampler,
        pass3_scheduler,
        pass3_denoise,
        pass4_sampler,
        pass4_scheduler,
        pass4_denoise,
        noise_intensity,
        cfg_decay,
        contrast_stabilizer,
        proportional_steps,
        min_subpass_steps,
        **kwargs,
    ):
        raw_passes = [
            (pass1_sampler, pass1_scheduler, pass1_denoise),
            (pass2_sampler, pass2_scheduler, pass2_denoise),
            (pass3_sampler, pass3_scheduler, pass3_denoise),
            (pass4_sampler, pass4_scheduler, pass4_denoise),
        ]
        active_passes = [
            (smp, sch, float(den))
            for smp, sch, den in raw_passes
            if float(den) > 0.001
        ]

        flow = is_flow_model(model)
        base_samples = latent_image["samples"].clone()
        base_samples = comfy.sample.fix_empty_latent_channels(model, base_samples)
        noise_mask = latent_image.get("noise_mask", None)

        anchor_cache = {}
        staircase_grab = None

        # ---------------------------------------------------------
        # PASS 0: Full 1.00 Base Pass
        # ---------------------------------------------------------
        pass0_sigmas = get_sliced_sigmas(model, base_scheduler, steps, 1.0)
        sigma_max = float(pass0_sigmas[0]) if float(pass0_sigmas[0]) > 0 else 1.0
        init_noise = comfy.sample.prepare_noise(base_samples, seed, None)

        pass0_targets = {}
        if active_passes:
            if capture_mode == "Staircase Handoff":
                first_den = active_passes[0][2]
                pass0_targets[0] = first_den * sigma_max
            else:
                for idx, (_, _, den) in enumerate(active_passes):
                    pass0_targets[idx] = den * sigma_max

        def pass0_callback(step, x0, x, total_steps):
            nonlocal staircase_grab
            if not pass0_targets:
                return
            cur_sigma = float(pass0_sigmas[min(step, len(pass0_sigmas) - 1)])
            for idx, target_sig in list(pass0_targets.items()):
                if cur_sigma <= target_sig:
                    residual = extract_residual_noise(x, x0, cur_sigma, flow, init_noise)
                    if capture_mode == "Staircase Handoff":
                        staircase_grab = residual
                    else:
                        anchor_cache[idx] = residual
                    del pass0_targets[idx]

        sampler_obj = comfy.samplers.sampler_object(base_sampler)
        pass0_out = comfy.sample.sample_custom(
            model=model,
            noise=init_noise,
            cfg=cfg,
            sampler=sampler_obj,
            sigmas=pass0_sigmas,
            positive=positive,
            negative=negative,
            latent_image=base_samples,
            noise_mask=noise_mask,
            callback=pass0_callback,
            disable_pbar=False,
            seed=seed,
        )

        if active_passes:
            if capture_mode == "Staircase Handoff" and staircase_grab is None:
                staircase_grab = init_noise.clone()
            elif capture_mode == "Pass 0 Anchor":
                for idx in range(len(active_passes)):
                    if idx not in anchor_cache:
                        anchor_cache[idx] = init_noise.clone()

        current_latent = pass0_out.clone()
        active_cfg = cfg

        # ---------------------------------------------------------
        # FIBONACCI REFINEMENT PASSES (1 -> 4)
        # ---------------------------------------------------------
        for idx, (active_sampler, active_scheduler, fib_denoise) in enumerate(active_passes):
            loop_num = idx + 1

            if cfg > 1.0:
                active_cfg = max(1.0, active_cfg * cfg_decay)

            if proportional_steps:
                sub_steps = max(min_subpass_steps, int(round(steps * fib_denoise)))
            else:
                sub_steps = steps

            sub_sigmas = get_sliced_sigmas(model, active_scheduler, sub_steps, fib_denoise)
            start_sigma = float(sub_sigmas[0])
            if start_sigma <= 1e-5:
                continue

            if capture_mode == "Staircase Handoff":
                captured = staircase_grab if staircase_grab is not None else init_noise
            else:
                captured = anchor_cache.get(idx, init_noise)

            fresh = comfy.sample.prepare_noise(current_latent, seed + loop_num, None)
            blended_noise = slerp_noise(
                captured.to(current_latent.device),
                fresh.to(current_latent.device),
                noise_intensity,
            )

            next_target_sigma = None
            if capture_mode == "Staircase Handoff" and (idx + 1) < len(active_passes):
                next_den = active_passes[idx + 1][2]
                next_target_sigma = next_den * sigma_max
            grabbed_next = False

            def subpass_callback(step, x0, x, total_steps):
                nonlocal staircase_grab, grabbed_next
                if next_target_sigma is None or grabbed_next:
                    return
                cur_sigma = float(sub_sigmas[min(step, len(sub_sigmas) - 1)])
                if cur_sigma <= next_target_sigma:
                    staircase_grab = extract_residual_noise(x, x0, cur_sigma, flow, init_noise)
                    grabbed_next = True

            sub_sampler_obj = comfy.samplers.sampler_object(active_sampler)

            current_latent = comfy.sample.sample_custom(
                model=model,
                noise=blended_noise,
                cfg=active_cfg,
                sampler=sub_sampler_obj,
                sigmas=sub_sigmas,
                positive=positive,
                negative=negative,
                latent_image=current_latent,
                noise_mask=noise_mask,
                callback=subpass_callback,
                disable_pbar=False,
                seed=seed + loop_num,
            )

            current_latent = stabilize_latent_contrast(
                current_latent, pass0_out, contrast_stabilizer, flow
            )

        out_final = latent_image.copy()
        out_final["samples"] = current_latent

        out_pass0 = latent_image.copy()
        out_pass0["samples"] = pass0_out

        return (out_final, out_pass0)


NODE_CLASS_MAPPINGS = {
    "FaboSampler": FaboSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FaboSampler": "Fabo Sampler (Fibonacci Cascade)",
}
