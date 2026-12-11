const TAU = 2 * Math.PI;
const LABEL_GAP = Math.PI / 3;
const START = Math.PI / 2 + LABEL_GAP / 2;
const SWEEP = TAU - LABEL_GAP;
const EXCHANGE_RADIUS = .3;
const SECTOR_RADIUS = .419;
const SECTOR_COLORS = [
    "#7e8d73", "#bd965e", "#9b747e", "#8c91a1", "#b9927f",
    "#9ca86c", "#bf7660", "#748e90", "#b3a28b", "#937d9a",
];
const EXCHANGE_COLORS = ["#a94f37", "#ca866a", "#d8a68a", "#825a50"];

const SHELL = `
    <div class="explorer" aria-label="Universe Explorer" style="position:relative;">
        <div class="arc-connector" hidden style="position:absolute;height:2px;background:#795345;transform-origin:0 50%;pointer-events:none;z-index:3;"></div>
        <aside class="arc-detail" hidden style="position:absolute;box-sizing:border-box;width:min(210px, 68%);padding:12px 14px;background:#fffefa;border:1px solid #cdb39d;border-radius:10px;box-shadow:0 5px 20px #49332926;pointer-events:none;z-index:4;font-size:.85rem;">
            <strong class="arc-name" style="display:block;margin-bottom:7px;"></strong>
            <div style="display:flex;justify-content:space-between;color:#17603e;">BUY candidates <strong class="arc-buys"></strong></div>
            <div style="display:flex;justify-content:space-between;color:#a52d35;">SELL candidates <strong class="arc-sells"></strong></div>
            <div class="arc-neither-row" style="display:flex;justify-content:space-between;color:#615b52;gap:8px;">Neither criteria <strong class="arc-neither"></strong></div>
            <div style="border-top:1px solid #ded8ce;margin-top:7px;padding-top:7px;"><strong class="arc-rank"></strong><div style="font-size:.72rem;color:#615b52;">By BUY count · full universe</div></div>
        </aside>
        <div class="visual">
            <div class="radar">
                <canvas aria-hidden="true"></canvas>
                <div class="universe-total">
                    <strong></strong>
                    <span>companies</span>
                </div>
                <span class="ring-label exchange-ring-label" aria-hidden="true">Exchanges</span>
                <span class="ring-label sector-ring-label" aria-hidden="true">Sectors</span>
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
    return groups.map(({ label, count, buys, sells, neither, buyRank, rankTotal }, index) => {
        const end = start + SWEEP * count / total;
        const gap = groups.length > 1 ? Math.min(.024, (end - start) * .22) : 0;
        const segment = {
            label, count, buys, sells, neither, buyRank, rankTotal, kind, radius, thickness,
            start: start + gap, end: end - gap, color: palette[index % palette.length],
        };
        start = end;
        return segment;
    });
}

// Keep labels inside their own arc; use compact names for narrow segments.
const SHORT_LABELS = {
    "Communication Services": "Comm. Svcs", "Consumer Cyclical": "Cyclical",
    "Consumer Defensive": "Defensive", "Consumer Discretionary": "Discretionary",
    "Consumer Staples": "Staples", "Financial Services": "Financials",
    "Basic Materials": "Materials", "Information Technology": "Tech",
    "Technology": "Tech", "Real Estate": "Real Estate",
    "NYSE American": "NYSE Am.", "NYSE Arca": "Arca", "Cboe BZX": "BZX",
};

function drawSegmentLabel(ctx, segment, size) {
    const radius = size * segment.radius;
    const midpoint = START + (segment.start + segment.end) / 2;
    const available = radius * (segment.end - segment.start) - 5;
    const maxFont = Math.min(12, Math.max(9, size * .026));
    const candidates = [...new Set([segment.label, SHORT_LABELS[segment.label]].filter(Boolean))];
    let label = null;
    let fontSize = maxFont;
    for (const candidate of candidates) {
        for (let font = maxFont; font >= 8; font -= .5) {
            ctx.font = `650 ${font}px system-ui, sans-serif`;
            if (ctx.measureText(candidate).width <= available) {
                label = candidate;
                fontSize = font;
                break;
            }
        }
        if (label) break;
    }
    // Extremely small proportional slices cannot hold readable text.
    // Their full names remain available in the clickable legend and hover readout.
    if (!label) {
        // Narrow wedges can fit a short label across the band rather than along it.
        const across = size * segment.thickness - 5;
        const compact = SHORT_LABELS[segment.label] || segment.label;
        const initials = compact.split(/[\s.]+/).filter(Boolean).map(word => word[0]).join("");
        for (const candidate of [...new Set([compact, initials])]) {
            ctx.font = "650 8px system-ui, sans-serif";
            if (available < 8 || ctx.measureText(candidate).width > across) continue;
            ctx.save();
            ctx.translate(radius * Math.cos(midpoint), radius * Math.sin(midpoint));
            ctx.rotate(midpoint + (Math.cos(midpoint) < 0 ? Math.PI : 0));
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillStyle = "#241b17";
            ctx.strokeStyle = "rgba(255, 250, 243, .8)";
            ctx.lineWidth = 2;
            ctx.strokeText(candidate, 0, 0);
            ctx.fillText(candidate, 0, 0);
            ctx.restore();
            break;
        }
        return;
    }
    ctx.save();
    ctx.font = `650 ${fontSize}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#241b17";
    ctx.strokeStyle = "rgba(255, 250, 243, .8)";
    ctx.lineWidth = 2.5;
    ctx.lineJoin = "round";
    const reverse = Math.sin(midpoint) > 0;
    const direction = reverse ? -1 : 1;
    const letters = Array.from(label);
    const widths = letters.map(letter => ctx.measureText(letter).width);
    let offset = -widths.reduce((sum, width) => sum + width, 0) / 2;
    letters.forEach((letter, index) => {
        const angle = midpoint + direction * (offset + widths[index] / 2) / radius;
        ctx.save();
        ctx.translate(radius * Math.cos(angle), radius * Math.sin(angle));
        ctx.rotate(angle + direction * Math.PI / 2);
        ctx.strokeText(letter, 0, 0);
        ctx.fillText(letter, 0, 0);
        ctx.restore();
        offset += widths[index];
    });
    ctx.restore();
}

function drawBrain(ctx, size) {
    ctx.save();
    ctx.translate(0, -size * .083);
    ctx.scale(size / 430, size / 430);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    const outline = new Path2D(
        "M0-22 C-5-30-17-33-24-24 C-34-25-42-16-39-7 C-46-1-43 11-35 14 " +
        "C-34 24-24 26-18 23 C-14 30-4 29 0 22 C5 30 17 29 21 22 " +
        "C31 26 39 17 37 10 C45 5 44-7 37-10 C37-20 28-24 21-23 C16-31 5-29 0-22 Z",
    );
    const folds = new Path2D(
        "M0-22 C-4-14 3-8 0-1 C-3 7 3 12 0 22 " +
        "M-22-23 C-20-17-24-14-30-13 M-39-7 C-30-9-25-6-24 0 C-21 6-13 6-10 2 " +
        "M-17-16 C-10-19-7-14-9-9 M-35 14 C-31 8-22 8-18 13 C-15 17-10 18-6 15 " +
        "M-18 23 C-19 19-22 17-25 17 M20-23 C19-17 23-13 29-12 " +
        "M9-17 C8-9 16-6 21-9 M37-10 C29-9 26-2 20 1 C15 4 10 2 7-2 " +
        "M36 10 C31 5 24 7 20 13 C17 17 11 19 7 16 M22 22 C22 18 27 16 30 16",
    );
    ctx.fillStyle = "#f2d8c8";
    ctx.fill(outline);
    ctx.lineWidth = 1.85;
    ctx.strokeStyle = "#a44c36";
    ctx.stroke(outline);
    ctx.lineWidth = 1.25;
    ctx.stroke(folds);
    ctx.strokeStyle = "#c7836a";
    ctx.stroke(new Path2D("M-34-29 l-5-4 M-46-18 l-5-1 M31-29 l5-4 M44-19 l5-1 M5-35 l1-5"));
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
    root.querySelector(".exchange-ring-label").style.top = `${(0.5 + EXCHANGE_RADIUS) * 100}%`;
    root.querySelector(".sector-ring-label").style.top = `${(0.5 + SECTOR_RADIUS) * 100}%`;

    const rings = [
        ringSegments(data.exchanges, EXCHANGE_COLORS, "exchange", data.total, EXCHANGE_RADIUS, .094),
        ringSegments(data.sectors, SECTOR_COLORS, "sector", data.total, SECTOR_RADIUS, .084),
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
        core.addColorStop(0, "#fffaf3");
        core.addColorStop(1, "#f2e3d4");
        ctx.beginPath();
        ctx.arc(0, 0, size * .231, 0, TAU);
        ctx.fillStyle = core;
        ctx.fill();
        ctx.strokeStyle = "#dbc5b1";
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.strokeStyle = "#dfcebc";
        for (const radius of [.244, .36, .477]) {
            ctx.beginPath();
            ctx.arc(0, 0, size * radius, 0, TAU);
            ctx.stroke();
        }
        for (const ring of rings) {
            const { radius } = ring[0];
            ctx.beginPath();
            ctx.arc(0, 0, size * radius, START + SWEEP, START + TAU);
            ctx.lineWidth = 1;
            ctx.strokeStyle = "#cbb4a0";
            ctx.stroke();
            for (const segment of ring) {
                ctx.beginPath();
                ctx.arc(0, 0, size * segment.radius, START + segment.start, START + segment.end);
                ctx.lineWidth = size * segment.thickness;
                ctx.strokeStyle = segment.color;
                ctx.globalAlpha = highlighted && highlighted !== segment ? .6 : 1;
                ctx.stroke();
                if (highlighted === segment) {
                    for (const edge of [segment.radius - segment.thickness / 2, segment.radius + segment.thickness / 2]) {
                        ctx.beginPath();
                        ctx.arc(0, 0, size * edge, START + segment.start, START + segment.end);
                        ctx.lineWidth = 1.5;
                        ctx.strokeStyle = "#57382e";
                        ctx.stroke();
                    }
                }
            }
            ctx.globalAlpha = 1;
            for (const segment of ring) drawSegmentLabel(ctx, segment, size);
        }
        drawBrain(ctx, size);
    }

    const panel = root.querySelector(".arc-detail");
    const connector = root.querySelector(".arc-connector");
    const explorer = root.querySelector(".explorer");

    function positionDetail(segment) {
        if (!segment || !Number.isInteger(segment.buyRank)) {
            panel.hidden = connector.hidden = true;
            return;
        }
        panel.querySelector(".arc-name").textContent = segment.label;
        panel.querySelector(".arc-buys").textContent = number.format(segment.buys);
        panel.querySelector(".arc-sells").textContent = number.format(segment.sells);
        panel.querySelector(".arc-neither-row").style.display = Number.isInteger(segment.neither) ? "flex" : "none";
        panel.querySelector(".arc-neither").textContent = Number.isInteger(segment.neither) ? number.format(segment.neither) : "";
        panel.querySelector(".arc-rank").textContent =
            `#${segment.buyRank} of ${segment.rankTotal} ${segment.kind === "sector" ? "sectors" : "exchanges"}`;
        panel.hidden = connector.hidden = false;
        const bounds = explorer.getBoundingClientRect();
        const circle = canvas.getBoundingClientRect();
        const angle = START + (segment.start + segment.end) / 2;
        const x = circle.left - bounds.left + circle.width / 2 + Math.cos(angle) * circle.width * segment.radius;
        const y = circle.top - bounds.top + circle.height / 2 + Math.sin(angle) * circle.width * segment.radius;
        const width = panel.offsetWidth, height = panel.offsetHeight;
        const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
        const right = circle.right - bounds.left + 12;
        let left = right + width <= bounds.width - 8 ? right :
            (x < circle.left - bounds.left + circle.width / 2 ? circle.right - bounds.left - width : circle.left - bounds.left);
        left = clamp(left, 8, bounds.width - width - 8);
        const top = clamp(y - height / 2, 8, bounds.height - height - 8);
        panel.style.left = `${left}px`;
        panel.style.top = `${top}px`;
        const tx = x < left + width / 2 ? left : left + width;
        const ty = clamp(y, top + 10, top + height - 10);
        connector.style.left = `${x}px`;
        connector.style.top = `${y}px`;
        connector.style.width = `${Math.hypot(tx - x, ty - y)}px`;
        connector.style.transform = `rotate(${Math.atan2(ty-y, tx-x)}rad)`;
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
        positionDetail(segment);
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
        positionDetail(highlighted);
    });
    resize.observe(canvas);

    return () => {
        resize.disconnect();
        root.remove();
    };
}
