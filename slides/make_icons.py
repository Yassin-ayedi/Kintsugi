"""Draw the four pictures for the opening slide as transparent PNGs.

Same flat, outlined style as the slide's drawn molecule and flask. They are
illustrations only: no data behind them.
"""
import math
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "outputs" / "slides" / "canva"
LINE, PINK, BLUE, GOLD = "#8f6a12", "#ff8497", "#58c4e8", "#fdc65c"
GREEN, WHITE, DEEP = "#8fd39a", "#fffaf0", "#f0a93a"


def pen(width=9):
    return (f'stroke="{LINE}" stroke-width="{width}" stroke-linecap="round" '
            f'stroke-linejoin="round"')


def shine(d, width=8):
    return (f'<path d="{d}" fill="none" stroke="{WHITE}" stroke-width="{width}" '
            f'stroke-linecap="round"/>')


def spark(x, y, s=14):
    return f'<path d="M{x - s} {y}H{x + s}M{x} {y - s}V{y + s}" fill="none" {pen(6)}/>'


def dot(x, y, r, fill="none"):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" {pen(6)}/>'


def earth():
    land = (
        "M96 150 C130 105 188 92 214 112 C232 132 196 146 200 172 C206 196 244 190 240 222 "
        "C232 252 196 246 188 278 C182 302 160 318 146 296 C132 272 150 252 126 232 "
        "C98 214 72 190 96 150 Z",
        "M268 96 C300 106 330 134 342 166 C320 176 298 158 284 172 C262 182 244 160 256 140 "
        "C262 126 252 108 268 96 Z",
        "M282 238 C308 218 344 232 340 258 C326 292 300 320 276 324 C262 306 280 288 268 270 "
        "C262 256 270 246 282 238 Z",
    )
    body = [f'<circle cx="210" cy="215" r="150" fill="{BLUE}" {pen(10)}/>']
    body += [f'<path d="{d}" fill="{GREEN}" {pen(7)}/>' for d in land]
    body.append(shine("M94 190 C104 140 140 106 178 92", 11))
    # a thermometer: the planet is warming
    body.append(f'<path d="M348 62 a22 22 0 0 1 44 0 V150 a38 38 0 1 1 -44 0 Z" '
                f'fill="{WHITE}" {pen(8)}/>')
    body.append(f'<circle cx="370" cy="180" r="21" fill="{PINK}"/>')
    body.append(f'<path d="M370 178 V92" stroke="{PINK}" stroke-width="15" '
                f'stroke-linecap="round" fill="none"/>')
    body += [spark(52, 80), dot(62, 340, 9), dot(388, 330, 7), spark(130, 36, 10)]
    return body


def virus():
    body = []
    for k in range(10):
        a = math.radians(36 * k - 8)
        x1, y1 = 210 + 118 * math.cos(a), 210 + 118 * math.sin(a)
        x2, y2 = 210 + 164 * math.cos(a), 210 + 164 * math.sin(a)
        body.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" fill="none" {pen(10)}/>')
        body.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="22" '
                    f'fill="{GOLD if k % 2 else BLUE}" {pen(8)}/>')
    body.append(f'<circle cx="210" cy="210" r="125" fill="{PINK}" {pen(10)}/>')
    body.append(shine("M120 178 C132 138 160 116 194 108", 12))
    for x, y, r in ((262, 160, 22), (166, 262, 17), (268, 268, 12)):
        body.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#ffb3bf" {pen(5)}/>')
    for x in (176, 236):                                    # a small face
        body.append(f'<circle cx="{x}" cy="204" r="10" fill="{LINE}"/>')
    body.append(f'<path d="M180 246 Q207 226 236 246" fill="none" {pen(7)}/>')
    body += [spark(52, 52), dot(384, 66, 9)]
    return body


def bottle():
    body = ['<g transform="rotate(14 210 215)">',
            f'<rect x="176" y="42" width="68" height="40" rx="9" fill="{PINK}" {pen(9)}/>',
            f'<path d="M182 82 V108 C182 126 132 138 132 178 V348 C132 372 148 384 172 384 '
            f'H248 C272 384 288 372 288 348 V178 C288 138 238 126 238 108 V82 Z" '
            f'fill="#cdeefa" {pen(10)}/>',
            f'<rect x="132" y="214" width="156" height="84" fill="{BLUE}" {pen(8)}/>',
            f'<path d="M140 322 Q172 308 208 322 T280 320" fill="none" {pen(6)}/>',
            f'<path d="M144 192 Q176 180 200 190" fill="none" {pen(6)}/>',
            shine("M154 180 V204", 11), shine("M154 314 V352", 11),
            # recycle-like arrows on the label
            f'<path d="M188 270 L210 234 L232 270 Z" fill="none" stroke="{WHITE}" '
            f'stroke-width="9" stroke-linejoin="round"/>', "</g>"]
    body += [dot(66, 130, 11, GOLD), dot(86, 318, 8), spark(58, 232), spark(362, 76),
             dot(362, 330, 13, GREEN)]
    return body


def solution():
    """A tiny folded chain under a magnifying glass."""
    chain = [(98, 196), (130, 134), (200, 112), (264, 150), (232, 212), (160, 206),
             (118, 272), (188, 306), (264, 268)]
    colors = [PINK, GOLD, BLUE, GOLD, PINK, BLUE, GOLD, PINK, BLUE]
    body = [f'<path d="M294 316 L368 390" fill="none" stroke="{LINE}" stroke-width="52" '
            f'stroke-linecap="round"/>',
            f'<path d="M296 318 L366 388" fill="none" stroke="{DEEP}" stroke-width="32" '
            f'stroke-linecap="round"/>',
            f'<circle cx="190" cy="212" r="142" fill="{WHITE}" stroke="{LINE}" '
            f'stroke-width="30"/>',
            f'<circle cx="190" cy="212" r="142" fill="none" stroke="{GOLD}" '
            f'stroke-width="14"/>']
    body.append('<path d="M' + " L".join(f"{x} {y}" for x, y in chain)
                + f'" fill="none" {pen(10)}/>')
    body += [f'<circle cx="{x}" cy="{y}" r="19" fill="{c}" {pen(7)}/>'
             for (x, y), c in zip(chain, colors)]
    body.append(f'<path d="M74 178 C78 156 86 140 98 126" fill="none" stroke="{BLUE}" '
                f'stroke-width="11" stroke-linecap="round" opacity="0.55"/>')
    body += [spark(374, 92, 20), spark(342, 40, 11), dot(40, 360, 10, PINK), dot(388, 190, 8)]
    return body


ICONS = {"12_climate": earth, "13_disease": virus, "14_plastic": bottle,
         "15_tiny_solution": solution}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 840, "height": 840})
        for name, draw in ICONS.items():
            page.set_content(
                '<body style="margin:0;background:transparent">'
                '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="840" '
                f'viewBox="0 0 420 420">{"".join(draw())}</svg></body>')
            page.screenshot(path=str(OUT / f"{name}.png"), omit_background=True)
            print("wrote", name)
        browser.close()


if __name__ == "__main__":
    main()
