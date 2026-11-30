"""Draw the beer-style images used in README.md / README_zh.md.

GitHub READMEs cannot carry CSS, so colour comes from SVG images (en/zh versions):
  readme/nNN.svg                 numbered beer coasters placed in front of section titles
  readme/card_<model>_<lang>.svg Base / CPT / SFT checkpoint cards
  readme/pipeline_<lang>.svg     training stages, darker beer per stage, released checkpoints
  readme/footer_band.svg         clinking mugs and a small "Cheers for open source!"
Colours follow the project page palette (docs/index.html :root).

Run from anywhere:  python docs/build_readme_art.py
"""
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "static/images/readme"
STOUT, MALT, AMBER, HONEY, GOLD, FOAM = "#2a1708", "#6b3e1a", "#d9861c", "#f2b544", "#ffd77a", "#fff8ec"
SERIF = "'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, serif"
SCRIPT = "'Great Vibes', 'Snell Roundhand', 'Apple Chancery', 'Brush Script MT', 'URW Chancery L', cursive"
NS = 'xmlns="http://www.w3.org/2000/svg"'


def coaster(n):
    # The coaster sits in a 64-unit square; the extra 14 units on the right are
    # the gap before the heading text (a literal space would change GitHub's anchor).
    return f'<svg {NS} viewBox="0 0 78 64" width="78" height="64">{coaster_body(n)}</svg>'


def coaster_body(n):
    scallops = "".join(
        f'<circle cx="{32 + 27 * math.cos(i * 0.3927):.2f}" '
        f'cy="{32 + 27 * math.sin(i * 0.3927):.2f}" r="5"/>'
        for i in range(16)
    )
    return (
        f'<g fill="{FOAM}" stroke="{MALT}" stroke-width="1.4">{scallops}</g>'
        f'<circle cx="32" cy="32" r="27" fill="{FOAM}"/>'
        f'<circle cx="32" cy="32" r="22" fill="{AMBER}" stroke="{MALT}" stroke-width="1.6"/>'
        f'<path d="M15,30 A17,17 0 0 1 32,13" fill="none" stroke="{GOLD}" stroke-width="3" stroke-linecap="round"/>'
        f'<text x="32" y="40" text-anchor="middle" font-family="{SERIF}" font-weight="700" '
        f'font-size="22" fill="{STOUT}">{n:02d}</text>'
    )


GLASS = "M6,6 L10,54 Q11,58 15,58 L31,58 Q35,58 36,54 L40,6 Z"


def glass_body(level):
    """level: liquid top y (smaller = fuller). Foam overflows when the glass is full."""
    t = (level - 6) / 48
    lx, rx = 6 + 4 * t, 40 - 4 * t            # glass walls at the liquid line
    liquid = (f'<path d="M{lx:.2f},{level} L10,54 Q11,58 15,58 L31,58 Q35,58 36,54 L{rx:.2f},{level} Z" '
              f'fill="{AMBER}"/><path d="M{lx:.2f},{level} L{rx:.2f},{level} L{rx - .6:.2f},{level + 6} '
              f'L{lx + .6:.2f},{level + 6} Z" fill="{HONEY}"/>')
    if level <= 10:
        foam = (f'<g fill="{FOAM}" stroke="{MALT}" stroke-width="1.2"><circle cx="9" cy="8" r="5"/>'
                '<circle cx="18" cy="5" r="6"/><circle cx="28" cy="6" r="5.5"/><circle cx="37" cy="8" r="5"/></g>')
    else:
        step = (rx - lx - 7) / 3
        foam = f'<g fill="{FOAM}">' + "".join(
            f'<circle cx="{lx + 3.5 + i * step:.2f}" cy="{level - (i % 2) * .6:.1f}" r="3.5"/>' for i in range(4)) + "</g>"
    return f'{liquid}{foam}<path d="{GLASS}" fill="none" stroke="{MALT}" stroke-width="2" stroke-linejoin="round"/>'


MUG = (
    f'<path d="M22,46 C1,46 1,94 24,94" fill="none" stroke="{MALT}" stroke-width="7" stroke-linecap="round"/>'
    f'<path d="M17,30 L22,112 Q23,118 30,118 L72,118 Q79,118 80,112 L85,30 Z" fill="{AMBER}" '
    f'stroke="{MALT}" stroke-width="3" stroke-linejoin="round"/>'
    f'<path d="M18.2,48 L84,48 L85,30 L17,30 Z" fill="{HONEY}"/>'
    '<path d="M30,42 L33,108" stroke="#fff" stroke-opacity=".45" stroke-width="5" stroke-linecap="round"/>'
    f'<g fill="{FOAM}" stroke="{MALT}" stroke-width="1.5"><circle cx="24" cy="27" r="9"/>'
    '<circle cx="37" cy="21" r="11"/><circle cx="51" cy="23" r="11"/><circle cx="65" cy="20" r="11"/>'
    '<circle cx="78" cy="26" r="10"/></g>'
)


# ---------------------------------------------------------------------------
# Full-width pieces. They replace text headings and tables so the README is
# coloured from edge to edge (GitHub ignores CSS but renders SVG images).
# ---------------------------------------------------------------------------
CJK_SERIF = "'Songti SC', 'Noto Serif CJK SC', 'Source Han Serif SC', STSong, SimSun, serif"
SANS = "-apple-system, 'Segoe UI', 'Helvetica Neue', Arial, 'PingFang SC', 'Microsoft YaHei', sans-serif"
CREAM = "#fff3dc"
DEEP = "#b8640f"          # darkest beer, end of the pipeline


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def foam_edge(x0, x1, y, seed=0, r=(9, 14)):
    """A row of foam bubbles along y; deterministic so reruns give identical files."""
    out, x, i = [], x0, seed
    while x < x1:
        rad = r[0] + (i * 7 % 5) * (r[1] - r[0]) / 4
        out.append(f'<circle cx="{x:.0f}" cy="{y + (i * 3 % 4) - 2}" r="{rad:.1f}"/>')
        x += rad * 1.45
        i += 1
    return "".join(out)


def rising(xs, y0, y1, seed=0):
    """Animated bubbles rising from y0 to y1 (SMIL works inside <img> SVGs on GitHub)."""
    out = []
    for i, x in enumerate(xs):
        r = 2.5 + (i + seed) % 4
        dur = 4 + (i * 1.7 + seed) % 4
        out.append(f'<circle cx="{x}" cy="{y0}" r="{r}"><animate attributeName="cy" values="{y0};{y1}" '
                   f'dur="{dur:.1f}s" begin="-{(i * 1.3) % dur:.1f}s" repeatCount="indefinite"/>'
                   f'<animate attributeName="opacity" values="0;.8;.8;0" keyTimes="0;.15;.8;1" '
                   f'dur="{dur:.1f}s" begin="-{(i * 1.3) % dur:.1f}s" repeatCount="indefinite"/></circle>')
    return f'<g fill="{FOAM}" fill-opacity=".7">' + "".join(out) + "</g>"


def footer_band():
    swing = ('<animateTransform attributeName="transform" type="rotate" dur="3.6s" repeatCount="indefinite" '
             'keyTimes="0;0.18;0.4;0.46;0.52;0.78;1" '
             'values="0 42.5 118;0 42.5 118;13 42.5 118;8 42.5 118;12 42.5 118;0 42.5 118;0 42.5 118"/>')
    return (
        f'<svg {NS} viewBox="0 0 1200 220" width="1200" height="220" role="img" aria-label="Cheers for open source!">'
        f'<defs><g id="m"><g>{swing}{MUG}</g></g></defs>'
        f'<rect x="0" y="24" width="1200" height="196" rx="26" fill="{AMBER}"/>'
        f'<path d="M0,50 A26,26 0 0 1 26,24 L1174,24 A26,26 0 0 1 1200,50 L1200,66 L0,66 Z" fill="{HONEY}"/>'
        f'<path d="M0,176 L1200,176 L1200,194 A26,26 0 0 1 1174,220 L26,220 A26,26 0 0 1 0,194 Z" '
        f'fill="{DEEP}" fill-opacity=".35"/>'
        f'<g fill="{FOAM}"><rect x="8" y="12" width="1184" height="22" rx="11"/>{foam_edge(18, 1190, 24, 3, (11, 17))}</g>'
        f'{rising(range(40, 470, 34), 214, 60, 2)}{rising(range(740, 1180, 34), 214, 60, 5)}'
        '<g transform="translate(505,52) scale(.95)"><use href="#m"/></g>'
        '<g transform="translate(695,52) scale(-.95,.95)"><use href="#m"/></g>'
        f'<text x="600" y="205" text-anchor="middle" font-family="{SCRIPT}" font-size="26" '
        f'fill="{FOAM}">Cheers for open source!</text></svg>'
    )


CARDS = {  # key: (glass level, {lang: (stage label, name, two short lines)}); four cards sit in one row
    "base": (38, {"en": ("AFTER STAGE 3", "Base model", ["Understanding, T2I, editing", "Generation up to 1024²"]),
                  "zh": ("Stage 3 之后", "Base model", ["理解 · 文生图 · 单轮编辑", "生成最高 1024²"])}),
    "cpt": (26, {"en": ("AFTER STAGE 4", "CPT model", ["+ multi-turn & multi-ref editing", "Generation up to 2048²"]),
                 "zh": ("Stage 4 之后", "CPT model", ["新增多轮、多参考图编辑", "生成最高 2048²"])}),
    "sft": (16, {"en": ("AFTER STAGE 5", "SFT model", ["SFT on curated generation data", "Better quality & instructions"]),
                 "zh": ("Stage 5 之后", "SFT model", ["精选生成数据监督微调", "提升画质与指令遵循"])}),
    "dpo": (10, {"en": ("AFTER STAGE 6", "DPO model", ["DPO on top of the SFT model", "Last stage of the pipeline"]),
                 "zh": ("Stage 6 之后", "DPO model", ["基于 SFT model 偏好优化", "训练流程的最后一个阶段"])}),
}


def card(key, lang):
    level, text = CARDS[key]
    stage, name, lines = text[lang]
    font = CJK_SERIF if lang == "zh" else SERIF
    btn = "🤗 Hugging Face · coming soon" if lang == "en" else "🤗 Hugging Face · 即将发布"
    body = "".join(f'<text x="150" y="{124 + i * 24}" text-anchor="middle" font-family="{SANS}" font-size="15" '
                   f'fill="{MALT}">{esc(t)}</text>' for i, t in enumerate(lines))
    return (
        f'<svg {NS} viewBox="0 0 300 212" width="300" height="212" role="img" aria-label="{name}">'
        f'<rect x="2" y="2" width="296" height="208" rx="20" fill="{CREAM}"/>'
        f'<path d="M2,22 A20,20 0 0 1 22,2 L278,2 A20,20 0 0 1 298,22 L298,84 L2,84 Z" fill="{AMBER}"/>'
        f'<path d="M2,22 A20,20 0 0 1 22,2 L278,2 A20,20 0 0 1 298,22 L298,30 L2,30 Z" fill="{HONEY}"/>'
        f'<g fill="{CREAM}">{foam_edge(5, 296, 86, len(key), (6, 9))}</g>'
        f'<rect x="2" y="2" width="296" height="208" rx="20" fill="none" stroke="{MALT}" stroke-width="2"/>'
        f'<circle cx="44" cy="44" r="31" fill="{FOAM}" stroke="{MALT}" stroke-width="1.8"/>'
        f'<g transform="translate(24.5,17) scale(.85)">{glass_body(level)}</g>'
        f'<text x="86" y="36" font-family="{SANS}" font-weight="700" font-size="12" letter-spacing="1.2" '
        f'fill="{STOUT}" fill-opacity=".75">{esc(stage)}</text>'
        f'<text x="86" y="66" font-family="{font}" font-weight="700" font-size="26" fill="{STOUT}">{name}</text>'
        f'{body}'
        f'<rect x="18" y="164" width="264" height="32" rx="16" fill="{STOUT}"/>'
        f'<text x="150" y="185" text-anchor="middle" font-family="{SANS}" font-weight="700" font-size="13" '
        f'fill="{GOLD}">{btn}</text></svg>'
    )


STAGES = {
    "en": [("BACKBONE", ["Qwen3-VL-4B"], "Instruct"), ("STAGE 1", ["Warm-up"], "10K steps"),
           ("STAGE 2", ["Joint", "pretraining"], "100K steps"), ("STAGE 3", ["High-res.", "pretraining"], "150K steps"),
           ("STAGE 4", ["Capability", "expansion"], "40K steps"), ("STAGE 5", ["SFT"], "10K steps"),
           ("STAGE 6", ["DPO"], "preference opt.")],
    "zh": [("主干模型", ["Qwen3-VL-4B"], "Instruct"), ("STAGE 1", ["预热"], "10K steps"),
           ("STAGE 2", ["联合预训练"], "100K steps"), ("STAGE 3", ["高分辨率", "预训练"], "150K steps"),
           ("STAGE 4", ["能力扩展"], "40K steps"), ("STAGE 5", ["监督微调"], "10K steps"),
           ("STAGE 6", ["DPO"], "偏好优化")],
}


def pipeline(lang):
    """Training pipeline: the beer darkens stage by stage; released checkpoints hang below."""
    font = CJK_SERIF if lang == "zh" else SERIF
    fills = [STOUT, "#ffe6a8", GOLD, HONEY, AMBER, DEEP, "#8a4a0c"]
    inks = [GOLD, STOUT, STOUT, STOUT, STOUT, FOAM, FOAM]
    w, gap, x0 = 146, 28, 5
    out = []
    for i, (tag, name, sub) in enumerate(STAGES[lang]):
        x = x0 + i * (w + gap)
        out.append(f'<rect x="{x}" y="20" width="{w}" height="124" rx="18" fill="{fills[i]}" stroke="{MALT}" stroke-width="2"/>')
        out.append(f'<text x="{x + w / 2}" y="46" text-anchor="middle" font-family="{SANS}" font-weight="700" '
                   f'font-size="13" letter-spacing="1.5" fill="{inks[i]}" fill-opacity=".8">{esc(tag)}</text>')
        top = 82 if len(name) == 1 else 72
        for j, t in enumerate(name):
            out.append(f'<text x="{x + w / 2}" y="{top + j * 24}" text-anchor="middle" font-family="{font}" '
                       f'font-weight="700" font-size="19" fill="{inks[i]}">{esc(t)}</text>')
        out.append(f'<text x="{x + w / 2}" y="130" text-anchor="middle" font-family="{SANS}" font-size="13" '
                   f'fill="{inks[i]}" fill-opacity=".75">{esc(sub)}</text>')
        if i:
            ax = x - gap
            out.append(f'<path d="M{ax + 8},82 L{ax + gap - 10},82 M{ax + gap - 18},74 L{ax + gap - 10},82 '
                       f'L{ax + gap - 18},90" fill="none" stroke="{MALT}" stroke-width="3" stroke-linecap="round" '
                       'stroke-linejoin="round"/>')
        if i >= 3:
            label = ["Base model", "CPT model", "SFT model", "DPO model"][i - 3]
            cx = x + w / 2
            out.append(f'<path d="M{cx},146 L{cx},164" stroke="{MALT}" stroke-width="2.5" stroke-dasharray="4 4"/>'
                       f'<rect x="{cx - 66}" y="164" width="132" height="34" rx="17" fill="{FOAM}" stroke="{AMBER}" '
                       f'stroke-width="2.5"/><text x="{cx}" y="187" text-anchor="middle" font-family="{SANS}" '
                       f'font-weight="700" font-size="15" fill="{MALT}">🤗 {label}</text>')
    return (f'<svg {NS} viewBox="0 0 1200 206" width="1200" height="206" role="img" '
            f'aria-label="Training pipeline">{"".join(out)}</svg>')


def todo_icon(done):
    """To-Do list icons: a full mug with a check badge (done) or an empty dashed glass (to do)."""
    if done:
        body = (f'<path d="M7,14 C1,14 1,25 8,25" fill="none" stroke="{MALT}" stroke-width="2.6" stroke-linecap="round"/>'
                f'<path d="M6,9 L8,32 Q8.5,34 11,34 L23,34 Q25.5,34 26,32 L28,9 Z" fill="{AMBER}" stroke="{MALT}" '
                'stroke-width="2" stroke-linejoin="round"/>'
                f'<g fill="{FOAM}" stroke="{MALT}" stroke-width="1.3"><circle cx="9" cy="9" r="3.6"/>'
                '<circle cx="14.5" cy="6.5" r="4.2"/><circle cx="20.5" cy="7" r="4"/><circle cx="25.5" cy="9" r="3.4"/></g>'
                f'<circle cx="29" cy="28" r="7" fill="{STOUT}"/>'
                f'<path d="M25.8,28 L28.2,30.4 L32.4,25.6" fill="none" stroke="{GOLD}" stroke-width="2.2" '
                'stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        body = (f'<path d="M7,8 L9.5,32 Q10,34 12.5,34 L21.5,34 Q24,34 24.5,32 L27,8 Z" fill="{CREAM}" '
                f'stroke="{MALT}" stroke-width="2" stroke-dasharray="3.2 2.4" stroke-linejoin="round"/>'
                f'<g fill="{HONEY}"><circle cx="15" cy="27" r="1.6"/><circle cx="19" cy="22" r="1.2"/>'
                '<circle cx="16" cy="17" r="0.9"/></g>')
    return f'<svg {NS} viewBox="0 0 38 38" width="38" height="38">{body}</svg>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"footer_band.svg": footer_band(), "todo_done.svg": todo_icon(True), "todo_open.svg": todo_icon(False)}
    files.update({f"n{i:02d}.svg": coaster(i) for i in range(1, 10)})
    for lang in ("en", "zh"):
        for key in CARDS:
            files[f"card_{key}_{lang}.svg"] = card(key, lang)
        files[f"pipeline_{lang}.svg"] = pipeline(lang)
    for name, svg in files.items():
        (OUT / name).write_text(svg, encoding="utf-8")
    print(f"wrote {len(files)} files to {OUT}")


if __name__ == "__main__":
    main()
