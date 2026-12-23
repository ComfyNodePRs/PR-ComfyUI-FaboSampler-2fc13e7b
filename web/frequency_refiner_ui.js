import { app } from "../../scripts/app.js";

const PRESET_CONFIGS = {
    "Natural Portrait": {
        highlight_edge_boost: 0.14,
        shadow_crevice_depth: 0.10,
        mid_freq_boost: 0.03,
        micro_harmonic_grain: 0.02,
        harmonic_scale: 36.0,
        edge_protection: 0.78,
        sigma_taper: 0.65,
        subpass_decay: 0.65,
    },
    "Intricate Armor / Texture": {
        highlight_edge_boost: 0.24,
        shadow_crevice_depth: 0.22,
        mid_freq_boost: 0.07,
        micro_harmonic_grain: 0.06,
        harmonic_scale: 44.0,
        edge_protection: 0.50,
        sigma_taper: 0.50,
        subpass_decay: 0.70,
    },
    "Architectural Crisp": {
        highlight_edge_boost: 0.20,
        shadow_crevice_depth: 0.18,
        mid_freq_boost: 0.08,
        micro_harmonic_grain: 0.01,
        harmonic_scale: 24.0,
        edge_protection: 0.60,
        sigma_taper: 0.60,
        subpass_decay: 0.65,
    },
    "Cymatic Filigree": {
        highlight_edge_boost: 0.16,
        shadow_crevice_depth: 0.14,
        mid_freq_boost: 0.05,
        micro_harmonic_grain: 0.11,
        harmonic_scale: 28.0,
        edge_protection: 0.35,
        sigma_taper: 0.45,
        subpass_decay: 0.75,
    },
};

const SLIDER_KEYS = [
    "highlight_edge_boost",
    "shadow_crevice_depth",
    "mid_freq_boost",
    "micro_harmonic_grain",
    "harmonic_scale",
    "edge_protection",
    "sigma_taper",
    "subpass_decay",
];

app.registerExtension({
    name: "FaboSampler.FrequencyDetailRefinerUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "FrequencyDetailRefiner") {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

            const presetWidget = this.widgets?.find((w) => w.name === "preset");
            if (!presetWidget) {
                return r;
            }

            let isApplyingPreset = false;

            const applyPresetValues = (presetName) => {
                const cfg = PRESET_CONFIGS[presetName];
                if (!cfg) return;

                isApplyingPreset = true;
                for (const key of SLIDER_KEYS) {
                    const widget = this.widgets?.find((w) => w.name === key);
                    if (widget && cfg[key] !== undefined) {
                        widget.value = cfg[key];
                        if (typeof widget.callback === "function") {
                            widget.callback(widget.value);
                        }
                    }
                }
                isApplyingPreset = false;
                this.setDirtyCanvas(true, true);
            };

            // Hook the preset dropdown so selecting a preset snaps all sliders immediately
            const origPresetCallback = presetWidget.callback;
            presetWidget.callback = function (value) {
                if (typeof origPresetCallback === "function") {
                    origPresetCallback.apply(this, arguments);
                }
                applyPresetValues(value);
            };

            // If the user manually adjusts any slider, automatically switch preset to "Custom (Manual Sliders)"
            for (const key of SLIDER_KEYS) {
                const sliderWidget = this.widgets?.find((w) => w.name === key);
                if (!sliderWidget) continue;

                const origSliderCallback = sliderWidget.callback;
                sliderWidget.callback = function (value) {
                    if (typeof origSliderCallback === "function") {
                        origSliderCallback.apply(this, arguments);
                    }
                    if (!isApplyingPreset && presetWidget.value !== "Custom (Manual Sliders)") {
                        presetWidget.value = "Custom (Manual Sliders)";
                    }
                };
            }

            // Snap initial defaults on creation if a named preset is active
            if (presetWidget.value && presetWidget.value !== "Custom (Manual Sliders)") {
                applyPresetValues(presetWidget.value);
            }

            return r;
        };
    },
});
