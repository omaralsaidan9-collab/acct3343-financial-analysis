const TAU = 2 * Math.PI;
const START = -Math.PI / 2;
const SECTOR_COLORS = [
    "#65d4ea", "#72c8a8", "#ecc481", "#a6a9f1", "#e493a5",
    "#60b4d6", "#b2d58a", "#d2a1df", "#f0a778", "#91b6e5",
];
const EXCHANGE_COLORS = ["#53d1e5", "#619bfb", "#93e6c6", "#a5afd7"];

const SHELL = `
    <div class="explorer" aria-label="Universe Explorer">
        <div class="visual">
            <div class="radar">
                <canvas aria-hidden="true"></canvas>
                <div class="universe-total">
                    <strong></strong>
                    <span>companies</span>
                </div>
            </div>
            <p class="readout">Select a segment or label to open the screener.</p>
        </div>
        <div class="legend">
            <section aria-label="Exchanges">
                <h3>Exchanges <span>Inner ring</span></h3>
                <div class="legend-list exchanges"></div>
            </section>
            <section aria-label="Sectors">
                <h3>Sectors <span>Outer ring</span></h3>
                <div class="legend-list sectors"></div>
            </section>
        </div>
    </div>`;

function ringSegments(groups, palette, kind, total, radius, thickness) {
    let start = 0;
    return groups.map(({ label, count }, index) => {
        const end = start + TAU * count / total;
        const segment = { label, count, kind, radius, thickness, start, end, color: palette[index % palette.length] };
        start = end;
        return segment;
    });
}

function drawBrain(ctx, size) {
    ctx.save();
    ctx.translate(0, -size * .075);
    ctx.scale(size / 560, size / 560);
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#91e4ef";
    ctx.lineCap = "round";
    ctx.shadowColor = "#55d1ec";
    ctx.shadowBlur = 6;

    const hemisphere = new Path2D(
        "M-3-21 C-7-29-19-29-24-23 C-34-22-37-14-35-8 C-42-2-39 8-34 11 " +
        "C-35 20-27 25-20 24 C-16 30-5 29-3 21 Z",
    );
    const folds = new Path2D(
        "M-7-17 C-14-20-19-16-18-10 M-23-22 C-25-17-26-14-30-12 " +
        "M-34-8 C-27-9-24-6-22-1 C-18 3-13 4-7 1 M-14-9 C-16-5-15-3-13-1 " +
        "M-34 11 C-28 6-21 6-18 11 C-16 16-12 18-7 16 M-20 24 C-23 18-24 15-28 14 " +
        "M-7 8 C-11 7-14 8-16 11",
    );
    for (const side of [1, -1]) {
        ctx.save();
        ctx.scale(side, 1);
        ctx.fillStyle = "#123c53";
        ctx.fill(hemisphere);
        ctx.stroke(hemisphere);
        ctx.lineWidth = .95;
        ctx.strokeStyle = "#6ec8dd";
        ctx.stroke(folds);
        ctx.restore();
    }
    ctx.restore();
}

export default function mount({ data, parentElement, setTriggerValue }) {
    // The component's markup is static. Dataset labels enter the DOM as text.
    const root = document.createElement("div");
    root.innerHTML = SHELL;
    parentElement.appendChild(root);
    const canvas = root.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    const readout = root.querySelector(".readout");
    const number = new Intl.NumberFormat();
    const percentage = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
    const formatShare = count => percentage.format(count / data.total);
    root.querySelector(".universe-total strong").textContent = number.format(data.total);

    const rings = [
        ringSegments(data.exchanges, EXCHANGE_COLORS, "exchange", data.total, .305, .096),
        ringSegments(data.sectors, SECTOR_COLORS, "sector", data.total, .414, .084),
    ];
    let highlighted = null;
    let size = 0;

    function draw() {
        if (!ctx || !size) return;
        const scale = canvas.width / size;
        ctx.setTransform(scale, 0, 0, scale, 0, 0);
        ctx.clearRect(0, 0, size, size);
        ctx.translate(size / 2, size / 2);

        const core = ctx.createRadialGradient(0, -size * .03, 0, 0, 0, size * .238);
        core.addColorStop(0, "#153e56");
        core.addColorStop(.75, "#102537");
        core.addColorStop(1, "#0a1a2a");
        ctx.beginPath();
        ctx.arc(0, 0, size * .231, 0, TAU);
        ctx.fillStyle = core;
        ctx.fill();
        ctx.strokeStyle = "#386a7b";
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.strokeStyle = "#28475b";
        for (const radius of [.244, .369, .477]) {
            ctx.beginPath();
            ctx.arc(0, 0, size * radius, 0, TAU);
            ctx.stroke();
        }
        for (let tick = 0; tick < 72; tick++) {
            const angle = tick * TAU / 72 + START;
            const start = size * (tick % 6 === 0 ? .464 : .471);
            ctx.beginPath();
            ctx.moveTo(start * Math.cos(angle), start * Math.sin(angle));
            ctx.lineTo(size * .474 * Math.cos(angle), size * .474 * Math.sin(angle));
            ctx.stroke();
        }

        for (const ring of rings) {
            for (const segment of ring) {
                const gap = ring.length > 1 ? Math.min(.025, (segment.end - segment.start) * .22) : 0;
                ctx.beginPath();
                ctx.arc(0, 0, size * segment.radius, START + segment.start + gap, START + segment.end - gap);
                ctx.lineWidth = size * segment.thickness;
                ctx.strokeStyle = segment.color;
                ctx.globalAlpha = highlighted === segment ? 1 : highlighted ? .58 : .87;
                ctx.stroke();
                if (highlighted === segment) {
                    for (const edge of [segment.radius - segment.thickness / 2, segment.radius + segment.thickness / 2]) {
                        ctx.beginPath();
                        ctx.arc(0, 0, size * edge, START + segment.start + gap, START + segment.end - gap);
                        ctx.lineWidth = 1.5;
                        ctx.strokeStyle = "#eafcff";
                        ctx.stroke();
                    }
                }
            }
        }
        ctx.globalAlpha = 1;
        drawBrain(ctx, size);
    }

    function highlight(segment) {
        if (highlighted === segment) return;
        highlighted?.button.classList.remove("is-highlighted");
        highlighted = segment;
        highlighted?.button.classList.add("is-highlighted");
        readout.textContent = segment
            ? `${segment.label} · ${number.format(segment.count)} companies · ${formatShare(segment.count)}`
            : "Select a segment or label to open the screener.";
        draw();
    }

    function select(segment) {
        setTriggerValue("selection", { kind: segment.kind, label: segment.label });
    }

    for (const [index, ring] of rings.entries()) {
        const container = root.querySelector(index === 0 ? ".exchanges" : ".sectors");
        for (const segment of ring) {
            const button = document.createElement("button");
            button.type = "button";
            button.setAttribute("aria-label",
                `Open ${segment.label} in the screener, ${number.format(segment.count)} companies, ${formatShare(segment.count)} of the universe`);
            for (const [className, value] of [
                ["swatch", ""], ["label", segment.label], ["count", number.format(segment.count)],
                ["share", formatShare(segment.count)],
            ]) {
                const item = document.createElement("span");
                item.className = className;
                item.textContent = value;
                if (className === "swatch") item.style.backgroundColor = segment.color;
                button.append(item);
            }
            segment.button = button;
            button.addEventListener("pointerenter", () => highlight(segment));
            button.addEventListener("pointerleave", () => {
                if (!button.matches(":focus-visible")) highlight(null);
            });
            button.addEventListener("focus", () => highlight(segment));
            button.addEventListener("blur", () => highlight(null));
            button.addEventListener("click", () => select(segment));
            container.append(button);
        }
    }

    function hitTest(event) {
        const bounds = canvas.getBoundingClientRect();
        const x = event.clientX - bounds.left - bounds.width / 2;
        const y = event.clientY - bounds.top - bounds.height / 2;
        const radius = Math.hypot(x, y) / bounds.width;
        const angle = (Math.atan2(y, x) - START + TAU) % TAU;
        for (const ring of rings) {
            const segment = ring.find(item => Math.abs(radius - item.radius) <= item.thickness / 2
                && angle >= item.start && angle < item.end);
            if (segment) return segment;
        }
        return null;
    }

    canvas.addEventListener("pointermove", event => {
        const segment = hitTest(event);
        canvas.style.cursor = segment ? "pointer" : "";
        highlight(segment);
    });
    canvas.addEventListener("pointerleave", () => highlight(null));
    canvas.addEventListener("click", event => {
        const segment = hitTest(event);
        if (segment) select(segment);
    });

    const resize = new ResizeObserver(() => {
        const nextSize = canvas.getBoundingClientRect().width;
        if (!nextSize) return;
        const resolution = Math.round(nextSize * Math.min(window.devicePixelRatio || 1, 2));
        if (nextSize === size && canvas.width === resolution) return;
        size = nextSize;
        canvas.width = canvas.height = resolution;
        draw();
    });
    resize.observe(canvas);

    return () => {
        resize.disconnect();
        root.remove();
    };
}
