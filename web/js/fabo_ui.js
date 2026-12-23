import { app } from "../../scripts/app.js";

function createSpacerWidget(name, labelText) {
    return {
        name,
        type: "fabo_spacer",
        value: null,
        options: { serialize: false },
        draw(ctx, node, widgetWidth, y, widgetHeight) {
            const margin = 12;
            const midY = y + widgetHeight * 0.5;

            ctx.save();
            ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
            ctx.lineWidth = 1;

            if (labelText) {
                ctx.font = "10px sans-serif";
                ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";

                const textWidth = ctx.measureText(labelText).width;
                const center = widgetWidth * 0.5;
                const gap = textWidth * 0.5 + 8;

                // Left line
                ctx.beginPath();
                ctx.moveTo(margin, midY);
                ctx.lineTo(Math.max(margin, center - gap), midY);
                ctx.stroke();

                // Right line
                ctx.beginPath();
                ctx.moveTo(Math.min(widgetWidth - margin, center + gap), midY);
                ctx.lineTo(widgetWidth - margin, midY);
                ctx.stroke();

                // Center label
                ctx.fillText(labelText, center, midY);
            } else {
                ctx.beginPath();
                ctx.moveTo(margin, midY);
                ctx.lineTo(widgetWidth - margin, midY);
                ctx.stroke();
            }
            ctx.restore();
        },
        computeSize(width) {
            return [width, 16];
        },
    };
}

app.registerExtension({
    name: "FaboSampler.VisualSpacers",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "FaboSampler") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);

            const dividers = [
                { before: "pass1_sampler", label: "PASS 1" },
                { before: "pass2_sampler", label: "PASS 2" },
                { before: "pass3_sampler", label: "PASS 3" },
                { before: "pass4_sampler", label: "PASS 4" },
                { before: "noise_coherence", label: "CASCADE CONTROLS" },
            ];

            for (const div of dividers) {
                const idx = this.widgets?.findIndex((w) => w.name === div.before);
                if (idx !== undefined && idx !== -1) {
                    const spacer = createSpacerWidget(`spacer_${div.before}`, div.label);
                    this.widgets.splice(idx, 0, spacer);
                }
            }

            this.setSize([this.size[0], this.computeSize()[1]]);
            return result;
        };
    },
});