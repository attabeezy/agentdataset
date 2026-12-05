"""Generate Figures/pipeline.drawio (the system diagram).

Export with draw.io:
    draw.io.exe -x -f pdf --crop -o raw.pdf pipeline.drawio

then outline the text (AAAI forbids CID/Identity-H fonts):
    mgs -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dNoOutputFonts -sOutputFile=pipeline.pdf raw.pdf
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
        badge(x + w - 44, y - 11)
    return cid


def badge(x, y):
    cells.append(
        f'<mxCell id="{_id()}" value="LLM" style="rounded=1;arcSize=40;html=1;fillColor={INK};'
        f'strokeColor=#FFFFFF;strokeWidth=1.5;fontColor=#FFFFFF;fontStyle=1;fontSize=14;'
        f'fontFamily={FONT};" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="40" height="20" as="geometry"/></mxCell>'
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
         exit=None, entry=None, sp=None, tp=None, both=False, label_pos=None, label_bg="#FFFFFF",
         label_off=None, end_size=7):
    style = (
        "edgeStyle=orthogonalEdgeStyle;rounded=1;arcSize=12;html=1;endArrow=block;endFill=1;"
        f"endSize={end_size};strokeColor={color};strokeWidth={width};fontFamily={FONT};fontSize=14;"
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
    if label_off:
        geo += f'<mxPoint x="{label_off[0]}" y="{label_off[1]}" as="offset"/>'
    geo += "</mxGeometry>"
    cells.append(
        f'<mxCell id="{_id()}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" '
        f'edge="1" parent="1"{attrs}>{geo}</mxCell>'
    )


# ---------------------------------------------------------------- layout grid
# The figure is set at 	extwidth (about 502pt). Keeping the drawing about 764px
# wide makes 14px text land at >= 9pt in the paper, as AAAI requires.
W, GAP, M = 156, 32, 22
COLS = [M + i * (W + GAP) for i in range(4)]
LANE_W = COLS[-1] + W + M
H = 82
TOP = 34          # lane header height
LANE_GAP = 22
DROP_X = 18       # handoff arrows enter the first box this far from its left edge
TITLE_X = M + DROP_X + 10  # lane titles start right of the handoff arrow
BODY, TITLE = 14, 15


def lane(y, h, num, title, pal, artifacts):
    rect(0, y, LANE_W, h, "#F7F8FA", "#D3D8DF")
    text(TITLE_X, y + 1, 300, 26,
         f"<b><span style='color:{pal[0]}'>{num}</span>&nbsp;&nbsp;{title}</b>", size=16, color=pal[2])
    files = " &#183; ".join(escape(a) for a in artifacts)
    width = int(len(" . ".join(artifacts)) * 8.4) + 4
    x = LANE_W - M - width
    note(x - 22, y + 5)
    text(x, y + 1, width, 26, f"<font face='Courier New'>{files}</font>", size=BODY, color="#14524E", align="right")


def note(x, y):
    cells.append(
        f'<mxCell id="{_id()}" value="" style="shape=note;size=6;html=1;fillColor=#F2F8F7;'
        f'strokeColor={TEAL};strokeWidth=1.4;" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="14" height="18" as="geometry"/></mxCell>'
    )


def b(col, y, title, body, pal, h=H, **kw):
    return box(COLS[col], y, W, h, title, body, pal, size=BODY, **kw)


# lane 1 ---------------------------------------------------------------------
L1, LH1 = 0, TOP + H + 10
lane(L1, LH1, "1", "Evidence acquisition", BLUE, ["sources", "parsed text", "claims.json"])
y1 = L1 + TOP
query = b(0, y1, "Research query", "the topic and the<br>population to study", BLUE)
disc = b(1, y1, "Discovery", "searches the web and<br>ranks papers by how<br>useful they look", BLUE, llm=True)
parse = b(2, y1, "Fetch + parse", "turns web pages and<br>PDFs into text, split<br>into pieces", BLUE)
extr = b(3, y1, "Claim extraction", "pulls out each number<br>with the sentence<br>that supports it", BLUE, llm=True)
for a, c in [(query, disc), (disc, parse), (parse, extr)]:
    edge(a, c, exit=(1, 0.5), entry=(0, 0.5))

# lane 2 ---------------------------------------------------------------------
L2 = L1 + LH1 + LANE_GAP
y2 = L2 + TOP
# Vertical gap between the agent-review row and the human-override row. The
# two-headed override arrow spans this gap, so it must be tall enough for both
# arrowheads to read as distinct (24px left them nearly touching).
ROW_GAP = 40
y2b = y2 + H + ROW_GAP
HB = 82
LH2 = TOP + H + ROW_GAP + HB + 10
lane(L2, LH2, "2", "Review and specification", GREEN, ["review decisions", "merge decisions", "parameters.json"])
claims = b(0, y2, "Claim pool", "every number found,<br>tagged as printed,<br>computed, or guessed", GREEN)
review = b(1, y2, "Agent review", "keeps, drops, or<br>flags each number<br>by who it describes", GREEN, llm=True)
merge = b(2, y2, "Cross-source merge", "joins numbers across<br>papers; by default,<br>averages same names", GREEN)
spec = b(3, y2, "Reviewed specification", "variable summaries<br>and correlations", GREEN)
human = b(1, y2b, "Human override", "a person can change<br>any of the agent's<br>decisions", AMBER, h=HB)
recon = b(2, y2b, "Reconciliation", "optional: merges only<br>if names, units, and<br>context match", GREEN, h=HB, dashed=True)
edge(claims, review, exit=(1, 0.5), entry=(0, 0.5))
edge(review, merge, exit=(1, 0.5), entry=(0, 0.5))
edge(merge, spec, exit=(1, 0.5), entry=(0, 0.5))
edge(human, review, exit=(0.5, 0), entry=(0.5, 1), color=AMBER[0], both=True, label="override", label_bg="#F7F8FA", label_off=(-40, 0))
edge(recon, merge, exit=(0.5, 0), entry=(0.5, 1), color=GRAY[0], dashed=True, label="replaces averaging", label_bg="#F7F8FA", label_off=(76, 0))

cx0 = COLS[0] + W / 2
cx3 = COLS[3] + W / 2
gap12 = L1 + LH1 + LANE_GAP / 2
# stage handoff: straight down from the last box, across the gap, down into the next stage
dx = COLS[0] + DROP_X
edge(extr, claims, exit=(0.5, 1), entry=(DROP_X / W, 0), width=2.2, end_size=9,
     points=[(cx3, gap12), (dx, gap12)], label="claims", label_bg="#FFFFFF")

# lane 3 ---------------------------------------------------------------------
L3 = L2 + LH2 + LANE_GAP
y3 = L3 + TOP
LH3 = TOP + H + 44
lane(L3, LH3, "3", "Synthesis and validation", PURPLE, ["data.csv", "DATACARD.md", "run_manifest.json"])
synth = b(0, y3, "Copula synthesis", "generates rows that<br>match each variable<br>and the correlations", PURPLE)
valid = b(1, y3, "Validation", "checks the table<br>against its inputs<br>and the evidence", PURPLE)
crit = b(2, y3, "Critique", "keep going, adjust<br>the noise level,<br>or stop", PURPLE, llm=True)
best = b(3, y3, "Best table + report", "the best-scoring table<br>and its report", PURPLE)
edge(synth, valid, exit=(1, 0.5), entry=(0, 0.5))
edge(valid, crit, exit=(1, 0.5), entry=(0, 0.5))
edge(crit, best, exit=(1, 0.5), entry=(0, 0.5))
loop_y = y3 + H + 26
edge(crit, synth, exit=(0.5, 1), entry=(0.5, 1), color=AMBER[0], width=2.2, end_size=9,
     points=[(COLS[2] + W / 2, loop_y), (cx0, loop_y)],
     label="refine: new noise level &#951;", label_bg="#F7F8FA")

gap23 = L2 + LH2 + LANE_GAP / 2
edge(spec, synth, exit=(0.5, 1), entry=(DROP_X / W, 0), width=2.2, end_size=9,
     points=[(cx3, gap23), (dx, gap23)], label="specification S", label_bg="#FFFFFF")

# legend (two rows) -----------------------------------------------------------
LY = L3 + LH3 + 16
lx = M


def legend_edge(color, dashed, label, width=1.8):
    global lx
    edge(sp=(lx, LY), tp=(lx + 40, LY), color=color, dashed=dashed, width=width)
    text(lx + 48, LY - 12, len(label) * 8 + 10, 24, label, size=BODY)
    lx += 48 + len(label) * 7.6 + 34


legend_edge(INK, False, "data flow")
legend_edge(AMBER[0], False, "refinement loop", width=2.0)
legend_edge(GRAY[0], True, "opt-in path")

LY += 23
lx = M
badge(lx, LY - 10)
text(lx + 48, LY - 12, 180, 24, "calls a language model", size=BODY)
lx += 48 + 180 + 20
cells.append(
    f'<mxCell id="{_id()}" value="" style="rounded=1;arcSize=20;html=1;fillColor={AMBER[1]};'
    f'strokeColor={AMBER[0]};strokeWidth=1.6;" vertex="1" parent="1">'
    f'<mxGeometry x="{lx}" y="{LY - 9}" width="30" height="18" as="geometry"/></mxCell>'
)
text(lx + 38, LY - 12, 150, 24, "human in the loop", size=BODY)
lx += 38 + 150 + 20
note(lx + 8, LY - 9)
text(lx + 30, LY - 12, 290, 24, "artifacts written to the session directory", size=BODY)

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
