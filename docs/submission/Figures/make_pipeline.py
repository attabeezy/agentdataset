"""Generate Figures/pipeline.drawio (the system diagram).

Export with draw.io:
    draw.io.exe -x -f pdf --crop -o pipeline.pdf pipeline.drawio
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

FONT = "Helvetica"
OUT = Path(__file__).with_name("pipeline.drawio")

# palette: (stroke, fill, text)
BLUE = ("#2F5C8A", "#E8F0FB", "#1B3A5C")
GREEN = ("#2E7D5B", "#E4F3EB", "#174A35")
PURPLE = ("#5B4B8A", "#EEEAF7", "#33295A")
AMBER = ("#B35C00", "#FDEFD9", "#7A3E00")
GRAY = ("#5F6670", "#FFFFFF", "#2B2F36")
TEAL = "#1F8A84"
INK = "#3A3F47"

cells: list[str] = []
_n = [1]


def _id() -> str:
    _n[0] += 1
    return f"c{_n[0]}"


def box(x, y, w, h, title, body, pal, dashed=False, llm=False, size=15):
    stroke, fill, text = pal
    cid = _id()
    label = f"<b style='font-size:{size + 1}px'>{escape(title)}</b><br>{body}"
    style = (
        "rounded=1;arcSize=10;whiteSpace=wrap;html=1;align=center;verticalAlign=middle;"
        f"fillColor={fill};strokeColor={stroke};fontColor={text};strokeWidth=1.6;"
        f"fontFamily={FONT};fontSize={size};spacing=6;"
        + ("dashed=1;dashPattern=6 4;" if dashed else "")
    )
    cells.append(
        f'<mxCell id="{cid}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" '
        f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
    )
    if llm:
        badge(x + w - 40, y - 10)
    return cid


def badge(x, y):
    cells.append(
        f'<mxCell id="{_id()}" value="LLM" style="rounded=1;arcSize=40;html=1;fillColor={INK};'
        f'strokeColor=#FFFFFF;strokeWidth=1.5;fontColor=#FFFFFF;fontStyle=1;fontSize=11;'
        f'fontFamily={FONT};" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="34" height="19" as="geometry"/></mxCell>'
    )


def rect(x, y, w, h, fill, stroke, arc=3, dashed=False):
    cells.append(
        f'<mxCell id="{_id()}" value="" style="rounded=1;arcSize={arc};html=1;fillColor={fill};'
        f'strokeColor={stroke};strokeWidth=1.2;{"dashed=1;" if dashed else ""}" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
    )


def text(x, y, w, h, html, size=15, color=INK, align="left"):
    cells.append(
        f'<mxCell id="{_id()}" value="{escape(html, {chr(34): "&quot;"})}" style="text;html=1;'
        f"align={align};verticalAlign=middle;fontFamily={FONT};fontSize={size};fontColor={color};"
        f'whiteSpace=wrap;" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
    )


def edge(src=None, tgt=None, points=(), color=INK, dashed=False, width=1.8, label="",
         exit=None, entry=None, sp=None, tp=None, both=False, label_pos=None, label_bg="#FFFFFF"):
    style = (
        "edgeStyle=orthogonalEdgeStyle;rounded=1;arcSize=12;html=1;endArrow=block;endFill=1;"
        f"endSize=7;strokeColor={color};strokeWidth={width};fontFamily={FONT};fontSize=14;"
        f"fontColor={color};labelBackgroundColor={label_bg};"
        + ("dashed=1;dashPattern=5 4;" if dashed else "")
        + ("startArrow=block;startFill=1;startSize=7;" if both else "")
    )
    if exit:
        style += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
    if entry:
        style += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
    attrs = ""
    if src:
        attrs += f' source="{src}"'
    if tgt:
        attrs += f' target="{tgt}"'
    pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
    geo = '<mxGeometry relative="1" as="geometry">'
    if label_pos is not None:
        geo = f'<mxGeometry x="{label_pos}" relative="1" as="geometry">'
    if sp:
        geo += f'<mxPoint x="{sp[0]}" y="{sp[1]}" as="sourcePoint"/>'
    if tp:
        geo += f'<mxPoint x="{tp[0]}" y="{tp[1]}" as="targetPoint"/>'
    if pts:
        geo += f'<Array as="points">{pts}</Array>'
    geo += "</mxGeometry>"
    cells.append(
        f'<mxCell id="{_id()}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" '
        f'edge="1" parent="1"{attrs}>{geo}</mxCell>'
    )


# ---------------------------------------------------------------- layout grid
W, GAP = 200, 36
COLS = [20 + i * (W + GAP) for i in range(4)]
LANE_W = COLS[-1] + W + 20
H = 92


def lane(y, h, num, title, pal):
    rect(0, y, LANE_W, h, "#F7F8FA", "#D3D8DF")
    text(LANE_W - 414, y + 5, 400, 26,
         f"<b><span style='color:{pal[0]}'>{num}</span>&nbsp;&nbsp;{title}</b>", size=16, color=pal[2], align="right")


# lane 1 ---------------------------------------------------------------------
L1 = 0
lane(L1, 156, "1", "Evidence acquisition", BLUE)
y1 = L1 + 44
query = box(COLS[0], y1, W, H, "Research query", "topic + target scope", BLUE)
disc = box(COLS[1], y1, W, H, "Discovery", "query expansion, search,<br>dedup, rank sources", BLUE, llm=True)
parse = box(COLS[2], y1, W, H, "Fetch + parse", "HTML / PDF to text;<br>8000-char chunks", BLUE)
extr = box(COLS[3], y1, W, H, "Claim extraction", "value + evidence passage<br>+ source + claim type", BLUE, llm=True)
for a, b in [(query, disc), (disc, parse), (parse, extr)]:
    edge(a, b, exit=(1, 0.5), entry=(0, 0.5))

# lane 2 ---------------------------------------------------------------------
L2 = 196
lane(L2, 252, "2", "Review and specification", GREEN)
y2 = L2 + 44
claims = box(COLS[0], y2, W, H, "Claim pool", "reported / derived / inferred;<br>unsupported kept", GREEN)
review = box(COLS[1], y2, W, H, "Agent review", "accept / reject / defer vs.<br>population, arm, time", GREEN, llm=True)
merge = box(COLS[2], y2, W, H, "Cross-source merge", "accepted claims; default:<br>average same-named", GREEN)
spec = box(COLS[3], y2, W, H, "Reviewed specification", "marginals +<br>pairwise correlations", GREEN)
y2b = y2 + H + 28
human = box(COLS[1], y2b, W, 76, "Human override", "<font face='Courier New'>review</font> command<br>changes any decision", AMBER)
recon = box(COLS[2], y2b, W, 76, "Reconciliation (opt-in)", "match name, unit, context;<br>keep studies apart", GREEN, dashed=True)
edge(claims, review, exit=(1, 0.5), entry=(0, 0.5))
edge(review, merge, exit=(1, 0.5), entry=(0, 0.5))
edge(merge, spec, exit=(1, 0.5), entry=(0, 0.5))
edge(human, review, exit=(0.5, 0), entry=(0.5, 1), color=AMBER[0], both=True, label="override", label_bg="#F7F8FA")
edge(recon, merge, exit=(0.5, 0), entry=(0.5, 1), color=GRAY[0], dashed=True, label="replaces averaging", label_bg="#F7F8FA")

# lane 1 -> lane 2 (Z return through the gap)
gap12 = (L1 + 156 + L2) / 2
cx0 = COLS[0] + W / 2
edge(extr, claims, exit=(0.5, 1), entry=(0.5, 0),
     points=[(COLS[3] + W / 2, gap12), (cx0, gap12)], label="claims", label_bg="#FFFFFF")

# lane 3 ---------------------------------------------------------------------
L3 = L2 + 252 + 40
lane(L3, 178, "3", "Synthesis and validation", PURPLE)
y3 = L3 + 44
synth = box(COLS[0], y3, W, H, "Copula synthesis", "parametric marginals;<br>Gaussian rank transform", PURPLE)
valid = box(COLS[1], y3, W, H, "Validation", "sampler: KS, corr., bias<br>trust: grounding", PURPLE)
crit = box(COLS[2], y3, W, H, "Critique", "continue, adjust<br>noise &#951;, or stop", PURPLE, llm=True)
best = box(COLS[3], y3, W, H, "Best table + report", "highest-scoring table<br>and its report", PURPLE)
edge(synth, valid, exit=(1, 0.5), entry=(0, 0.5))
edge(valid, crit, exit=(1, 0.5), entry=(0, 0.5))
edge(crit, best, exit=(1, 0.5), entry=(0, 0.5))
loop_y = y3 + H + 24
edge(crit, synth, exit=(0.5, 1), entry=(0.5, 1), color=AMBER[0], width=2.0,
     points=[(COLS[2] + W / 2, loop_y), (cx0, loop_y)],
     label="refine: new noise level &#951;", label_bg="#F7F8FA")

# lane 2 -> lane 3
gap23 = (L2 + 252 + L3) / 2
edge(spec, synth, exit=(0.5, 1), entry=(0.5, 0),
     points=[(COLS[3] + W / 2, gap23), (cx0, gap23)], label="specification S", label_bg="#FFFFFF")

# session directory ----------------------------------------------------------
SX, SW = LANE_W + 34, 178
SH = L3 + 178
rect(SX, 0, SW, SH, "#FFFFFF", GRAY[0], arc=4, dashed=False)
text(SX, 8, SW, 28, "<b>Session directory</b>", size=16, color=GRAY[2], align="center")


def file_card(y, lines, src):
    cid = _id()
    html = "<br>".join(f"<font face='Courier New'>{escape(l)}</font>" for l in lines)
    cells.append(
        f'<mxCell id="{cid}" value="{escape(html, {chr(34): "&quot;"})}" style="shape=note;size=12;'
        f"whiteSpace=wrap;html=1;fillColor=#F2F8F7;strokeColor={TEAL};strokeWidth=1.4;fontSize=14;"
        f'fontColor=#14524E;fontFamily={FONT};align=left;spacingLeft=10;" vertex="1" parent="1">'
        f'<mxGeometry x="{SX + 12}" y="{y}" width="{SW - 24}" height="{H}" as="geometry"/></mxCell>'
    )
    edge(src, cid, exit=(1, 0.5), entry=(0, 0.5), color=TEAL, dashed=True, width=1.6)


file_card(y1, ["sources", "parsed text", "claims.json"], extr)
file_card(y2, ["review decisions", "merge decisions", "parameters.json"], spec)
file_card(y3, ["data.csv", "DATACARD.md", "run_manifest.json"], best)

# legend ---------------------------------------------------------------------
LY = SH + 26
lx = 20


def legend_edge(color, dashed, label, width=1.8):
    global lx
    edge(sp=(lx, LY), tp=(lx + 44, LY), color=color, dashed=dashed, width=width)
    text(lx + 52, LY - 12, 170, 24, label, size=14)
    lx += 52 + len(label) * 7.4 + 30


legend_edge(INK, False, "data flow")
legend_edge(AMBER[0], False, "refinement loop", width=2.0)
legend_edge(TEAL, True, "artifact written")
legend_edge(GRAY[0], True, "opt-in path")
badge(lx, LY - 10)
text(lx + 42, LY - 12, 160, 24, "calls a language model", size=14)
lx += 42 + 170
cells.append(
    f'<mxCell id="{_id()}" value="" style="rounded=1;arcSize=20;html=1;fillColor={AMBER[1]};'
    f'strokeColor={AMBER[0]};strokeWidth=1.6;" vertex="1" parent="1">'
    f'<mxGeometry x="{lx}" y="{LY - 9}" width="30" height="18" as="geometry"/></mxCell>'
)
text(lx + 38, LY - 12, 160, 24, "human in the loop", size=14)

xml = (
    '<mxfile host="drawio"><diagram id="pipeline" name="pipeline">'
    '<mxGraphModel dx="1400" dy="900" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
    'arrows="1" fold="1" page="0" pageScale="1" pageWidth="1400" pageHeight="900" math="0" shadow="0">'
    '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
    + "".join(cells)
    + "</root></mxGraphModel></diagram></mxfile>"
)
OUT.write_text(xml, encoding="utf-8")
print(f"wrote {OUT}")
