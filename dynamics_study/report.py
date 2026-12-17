"""Build the short research report from the packaged tables and film stills."""

import os
from pathlib import Path
import pandas as pd, numpy as np, cv2
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit, ImageReader
from PIL import Image

folder = Path(
    os.getenv("PLEX_DIR", "/usr/share/fonts/truetype/artifacts/ibm-plex-sans")
)
for name, style in [("R", "400Regular"), ("B", "700Bold")]:
    pm.registerFont(TTFont(name, str(folder / f"IBMPlexSans_{style}.ttf")))
W, H = 612, 792
c = canvas.Canvas("Skeleton_Lab_Study.pdf", pagesize=(W, H))
c.setTitle("Skeleton Lab | What survives the camera?")
ink = "#112B3D"
mute = "#455F70"
teal = "#007765"
mint = "#5AE7C2"
orange = "#A33F1D"
paper = "#FCFBF7"
soft = "#E3F2ED"
pale = "#EDF1F2"
line = "#D1DFDF"


def rect(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def t(x, y, s, size=11, font="R", col=ink, align="left"):
    c.setFillColor(HexColor(col))
    c.setFont(font, size)
    if align == "right":
        c.drawRightString(x, H - y, s)
    else:
        c.drawString(x, H - y, s)


def para(y, s, w=526, x=43, size=11.3, leading=15.4, col=ink, bold=False):
    font = "B" if bold else "R"
    for a in simpleSplit(s, font, size, w):
        t(x, y, a, size, font, col)
        y += leading
    return y


def start(n, area, title):
    rect(0, 0, W, H, paper)
    t(43, 38, "SKELETON LAB     /     " + area.upper(), 9.4, "B", teal)
    t(569, 38, "16 DEC 2026", 9.4, "B", mute, "right")
    rect(43, 51, 526, 1, line)
    t(43, 91, title, 23, "B")
    rect(43, 749, 526, 1, line)
    t(
        43,
        767,
        "SMM    /    RESEARCH BUILD     •     SIMULATION AND MEASUREMENT",
        8.4,
        "B",
        mute,
    )
    t(569, 767, f"{n:02d}   /   09", 9.3, "B", teal, "right")


def h(y, s):
    t(43, y, s, 15, "B", teal)


def note(y, s, height=68):
    rect(43, y, 526, height, soft)
    rect(43, y, 3, height, teal)
    end = para(y + 19, s, w=495, x=56, size=10.6, leading=14, col=ink)
    assert end - 8 <= y + height, (s, end, y + height)


def table(y, names, rows, xx, height=24, em=(), size=10.6):
    for i, vals in enumerate([names] + rows):
        yy = y + i * height
        rect(
            43,
            yy,
            526,
            height,
            ink
            if not i
            else soft
            if i - 1 in em
            else pale
            if i % 2 == 0
            else "#F6F7F5",
        )
        for j, (x, s) in enumerate(zip(xx, vals)):
            t(
                x,
                yy + height * 0.68,
                str(s),
                size if i else min(size, 10),
                "B" if i == 0 or i - 1 in em else "R",
                paper if not i else teal if i - 1 in em else ink,
                "right" if j else "left",
            )
    return y + (len(rows) + 1) * height


def done():
    c.showPage()


from io import BytesIO
import json, base64

D = Path("study_v2")
z = pd.read_csv(D / "confirm_summary.csv")
a = z[(z.task == "all")].set_index(["views", "method"])
m = pd.read_csv(D / "confirm_scores.csv")
tr = np.load(D / "confirm_traces.npz")


def still(i, name, at, x, y, w):
    # Extract the embedded, illustrative WebP stills. Scoring always uses uncompressed measurements.
    group = next(g for g in embedded if g["id"] == i)
    img = Image.open(BytesIO(base64.b64decode(group["views"][name]["img"])))
    xx = at % 10 * 160
    yy = at // 10 * 160
    im = img.crop((xx, yy, xx + 160, yy + 160))
    c.drawImage(ImageReader(im), x, H - y - w, w, w)


def legend(x, y, name, col):
    rect(x, y - 4, 14, 2.3, col)
    t(x + 19, y, name, 9.5, "B", col)


def trace(x, y, w, he, series, top):
    for v in [0, top / 2, top]:
        yy = y + he * (1 - v / top)
        rect(x, yy, w, 0.6, line)
        t(x - 6, yy + 3, f"{v:.2f}", 8, "R", mute, "right")
    for k in range(5):
        t(x + w * k * 12 / 58 - 3, y + he + 14, f"{k} s", 8.4, "R", mute)
    for points, col, width in series:
        c.setLineJoin(1)
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(col))
        p = c.beginPath()
        for j, v in enumerate(points):
            f = p.lineTo if j else p.moveTo
            f(x + j * w / (len(points) - 1), H - y - he + he * v / top)
        c.drawPath(p, stroke=1, fill=0)


def jump(x, y, s, url):
    t(x, y, s, 10, "B", teal)
    c.linkURL(
        url, (x, H - y - 3, x + pm.stringWidth(s, "B", 10), H - y + 9), relative=0
    )


def label(y, s):
    t(43, y, s, 9.4, "B", mute)


def compact(y, s):
    return para(y, s, size=10.8, leading=14.4)


def ts(a):
    return f"{a:.5f}"


html = Path("Skeleton_Lab_Replay.html").read_text()
embedded = json.JSONDecoder().raw_decode(html.split("const clips=", 1)[1])[0]
start(1, "Research results", "What survives the camera?")
para(
    119,
    "Skeleton Lab now tests whether an estimator can reject recording errors while retaining genuine changes in movement. The strongest evidence concerns simulated motion and camera correction. Human transfer depends on the measurement.",
    size=12.4,
    leading=17.2,
)
for j, (name, title) in enumerate(
    [
        ("clean", "01    Clean simulation"),
        ("moving", "02    Camera and mask shift"),
        ("compound", "03    Combined stress"),
    ]
):
    x = 43 + 178 * j
    still(242, name, 23, x, 179, 170)
    t(x, 365, title, 9.6, "B", mute)
h(399, "A controlled result on 72 fresh motions")
para(
    422,
    "The adaptive estimator reduced mean absolute intensity error from 0.05062 to 0.01545 visible heights per second, a 69.5% reduction. It improved on prepared dense inverse search (DIS) for all 72 motions after averaging five views of each. This average gives the two difficult conditions 40% of the weight.",
)
for j, (value, caption) in enumerate(
    [
        ("312", "simulated motions"),
        ("1,404", "annotated SMM bouts"),
        ("95", "external RGB trials"),
    ]
):
    x = 43 + j * 178
    rect(x, 490, 170, 72, soft)
    t(x + 12, 521, value, 21, "B", teal)
    t(x + 12, 544, caption, 10.5, "R", ink)
h(598, "A different answer on real video")
para(
    621,
    "Across eight people performing whole-body exercises, compensating for camera motion reduced timing error under added shake. For timing against a wearable, ordinary DIS beat the frozen learned estimators. The targets, instruments and tasks differ.",
)
note(
    677,
    "Use the lab to compare measurements, find failure cases and plan independent recordings. Keep the uncorrected and corrected traces together. The evidence does not establish accurate human SMM intensity, hidden joint motion or robustness to every recording condition.",
    62,
)
done()

start(2, "Design", "One movement, several observations")
para(
    119,
    "The reference comes from a mechanically simulated body. The renderer projects each surface point into the next image. It checks depth and the identity of the visible segment at the destination. The cameras and image corruptions operate downstream of the controller.",
)
for j, (i, title) in enumerate(
    [(240, "Flapping"), (241, "Rocking"), (242, "Combined"), (244, "Rocking")]
):
    x = 43 + 133 * j
    still(i, "clean", 30, x, 181, 127)
    t(x, 324, f"{title}   /   {i}", 9.6, "B", mute)
h(357, "Separate movements before fitting")
table(
    371,
    ["Partition", "Motions", "Use"],
    [
        ["Training", "132", "Fit weights"],
        ["Validation", "36", "Select weights and warning cutoff"],
        ["First test", "72", "Expose failures under occlusion"],
        ["Confirmation", "72", "Check the revision on fresh seeds"],
    ],
    [51, 235, 558],
    height=22,
    em=(3,),
    size=10.3,
)
compact(
    502,
    "Each split has equal numbers of flapping, rocking and combined movements. A five-second trial has 60 images at 12 Hz. All its views remain together. The 72 confirmation motions produce 360 observed clips and 21,240 frame pairs. The independent unit for resampling is the simulated trajectory.",
)
h(587, "What realism means here")
compact(
    609,
    "The 500 Hz controller varies tempo, posture, arm length and shoulder breadth. Projected appearance varies with viewpoint, clothing and skin tone. All 312 trajectories passed the existing mechanical checks. Maximum sampled body overlap was below 1.83 mm. The largest joint tracking RMS was below 1°.",
)
note(
    678,
    "The renderer uses simplified meshes from the detailed Blender scene, 3× sampling per image axis and a depth buffer. Shared anatomy, a single room layout, approximate shading and synthetic masks constrain what this test can establish.",
    61,
)
done()

start(3, "Intensity", "An improvement with a boundary")
compact(
    119,
    "The target is the 75th percentile of visible projected speed in the clean view, divided by the height of its foreground mask. Estimates use the observed masks. When a screen obscures a hand, the target still includes what the clean camera saw. This deliberately tests recovery of missing information.",
)
h(193, "Mean absolute error by condition")
names = [
    ("clean", "Clean"),
    ("sensor", "Noise, flicker and JPEG"),
    ("moving", "Camera and mask shifts"),
    ("unseen", "Blur, shadow and screen"),
    ("compound", "Combined stress"),
    ("all", "Equal-weight average"),
]
table(
    207,
    ["Confirmation sample", "Prepared DIS", "Joint", "Expanded", "Adaptive"],
    [
        [title]
        + [ts(a.loc[(v, k), "mae"]) for k in ["raw", "joint", "broad", "switch"]]
        for v, title in names
    ],
    [51, 311, 390, 477, 559],
    height=23,
    em=(5,),
    size=10.1,
)
compact(
    390,
    "For the adaptive model, the absolute improvement over DIS was 0.03517 visible heights/s. A 95% paired bootstrap interval was 0.03191 to 0.03868, resampling trajectories within each task 10,000 times. On just the three ordinary conditions the reduction was 57.8%, from 0.02024 to 0.00853.",
)
h(469, "What changed after the first test")
compact(
    491,
    "On the first 72 test motions the joint model reduced average error from 0.01974 to 0.00895 on the three ordinary views. Blur with a moving shadow and screen reversed the result, raising error from 0.08471 to 0.09304. We retained the first results and trained a second model with randomized obstructions on the original training motions. It can also reduce its reliance on the DIS input.",
)
compact(
    578,
    "The adaptive rule switches to the expanded model when more than 3.80% of features exceed five training standard deviations. The exact cutoff is the original validation maximum. The rule switched on 2 of 216 ordinary clips, 72 of 72 screen clips and 70 of 72 combined clips in confirmation.",
)
note(
    662,
    "The confirmation used new motion seeds from the same simulator. The obstruction family helped design the revision. In combined stress alone, the expanded model slightly outperformed the switch. The five-view average is a design choice and does not estimate the prevalence of real noise.",
    73,
)
done()

start(4, "Dynamics", "Small errors can hide lost motion")
compact(
    118,
    "A measurement can look stable because it has lost real changes. For each clip we regress estimated intensity on the reference with a free intercept. Gain is the slope. A gain of 0.5 means a unit increase in reference intensity corresponds to half a unit in the fitted estimate.",
)
h(188, "The same flapping motion under two recording conditions")
legend(43, 210, "Reference", ink)
legend(150, 210, "Adaptive estimate", teal)
t(569, 210, "Motion 240    /    visible heights per second", 9, "R", mute, "right")
for j, (q, title) in enumerate(
    [(2, "Camera and mask shifts"), (3, "Blur, shadow and screen")]
):
    xx = 75 + j * 267
    t(xx, 237, title, 10.8, "B")
    trace(
        xx,
        251,
        220,
        91,
        [(tr["truth"][0, :, 0], ink, 1.3), (tr["switch"][0, q, :, 0], teal, 1.6)],
        0.10,
    )
    r = m[(m.id == 240) & (m.method == "switch") & (m.view == names[q][0])].iloc[0]
    t(
        xx,
        378,
        f"Gain {r.gain:.2f}     •     correlation {r.correlation:.2f}",
        9.8,
        "B",
        teal,
    )
h(417, "All 72 motions across five conditions")
table(
    431,
    ["Endpoint", "Prepared DIS", "Adaptive", "Preferred"],
    [
        ["Temporal SD error", "0.04723", "0.00469", "Lower"],
        ["Trace correlation", "0.658", "0.844", "Higher"],
        ["Mean signal gain", "0.905", "0.843", "Near 1"],
        ["Dominant frequency error", "0.353 Hz", "0.140 Hz", "Lower"],
        ["Image-half correlation error", "0.233", "0.084", "Lower"],
        ["Longest loop error", "0.00713", "0.00383", "Lower"],
    ],
    [51, 323, 439, 557],
    height=21.7,
    size=10.3,
)
compact(
    606,
    "The absolute gain error can vary strongly across movements even when the average slope is close to one. Flapping was most vulnerable. Adaptive gain averaged 0.846 for its ordinary views and only 0.445 for blur with an obstruction. Its mean correlation in that difficult condition was 0.489.",
)
note(
    677,
    "Even a frozen pose produced apparent speed. Under combined stress, mean false intensity across 12 frozen controls was 0.11152 for DIS and 0.01408 for adaptive estimation. In the clean controls DIS returned zero and the learned output averaged 0.00011.",
    62,
)
done()

start(5, "Theory", "Separating movement and error")
compact(
    119,
    "With a known reference, average the estimates at each time across matched views. Fit the centered average to the centered reference. This splits total mean squared error into four nonnegative terms. The identity holds even if the view errors are correlated.",
)
h(185, "Where error entered the five-view experiment")
sep = (
    pd.read_csv(D / "confirm_separation.csv").groupby("method").mean(numeric_only=True)
)
parts = [
    ("offset_mse", "Mean offset"),
    ("gain_mse", "Incorrect signal gain"),
    ("shape_mse", "Remaining trace distortion"),
    ("repeat_mse", "Variation across recordings"),
    ("mse", "Total squared error"),
]
table(
    199,
    ["Mean squared component", "Prepared DIS", "Adaptive"],
    [
        [title] + [f"{sep.loc[k, v] * 1e6:,.1f}" for k in ["raw", "switch"]]
        for v, title in parts
    ],
    [51, 402, 558],
    height=22,
    em=(4,),
)
compact(
    352,
    "Values are multiplied by one million, in squared visible heights/s. The same four terms sum to the total separately for each motion. Differences across recordings account for most of the reduction. With one unreferenced video, a shared bias can look exactly like genuine movement.",
)
h(431, "How much invariance can we demand?")
compact(
    453,
    "Represent each observation by a node. Put a directed edge between two nodes when the score can increase by at most a specified amount. Edges can limit sensitivity to small input differences or enforce a minimum contrast between different motions. A negative cycle proves the requirements conflict.",
)
compact(
    531,
    "For a feasible graph with point references, the least possible worst absolute error is half the largest positive excess of a reference difference over its shortest-path allowance. The companion proof handles interval references, unequal tolerances and infeasibility certificates.",
)
note(
    598,
    "On 12 archived synthetic transitions, exact agreement across 12 views and unit gain in two compressed speed features allowed at most 3.69% of the slowest-to-fastest reference contrast. A tolerance of 0.020 raised that cap to 27.71%. This bound depends on the representation and constraints.",
    74,
)
compact(
    697,
    "The graph solver agreed with independent linear programs on 120 random designs. See Measurement_Limits.pdf and reference_sampling/ for proofs and a separate randomized reference design.",
)
done()
start(6, "Estimator tests", "Does the extra machinery help?")
compact(
    119,
    "The temporal model starts from camera-corrected DIS. It observes 54 features per interval, including flow quantiles, local contrast, mask changes and background residuals. It receives no reference vectors, segment labels, activity labels, trial IDs or corruption names.",
)
h(187, "Objective comparison on ordinary confirmation views")
table(
    201,
    ["Estimator", "Speed MAE", "SD error", "Peak error", "Loop error"],
    [
        [title]
        + [
            ts(a.loc[("primary", v), k])
            for k in ["mae", "sd_error", "freq_error", "h1_error"]
        ]
        for v, title in [
            ("raw", "Prepared DIS"),
            ("accuracy", "Accuracy only"),
            ("no_loop", "Joint without loop"),
            ("joint", "Full joint"),
        ]
    ],
    [51, 279, 372, 469, 558],
    height=22,
    size=10.2,
)
compact(
    332,
    "The full objective includes error in level, temporal spread, successive changes, spectrum, image-half correlation, cross-view consistency and longest loop lifetime. The peak is from the intensity spectrum in Hz. Image halves are spatial regions and cannot identify anatomical coordination.",
)
compact(
    405,
    "The loop term uses exact first persistent homology of 27 six-sample delay windows, divided by the square root of six, over the binary field. Its critical edges supply piecewise gradients. Against Ripser the largest numerical discrepancy was below 0.0000002. This diagnostic differs from mask-based PRISM periodicity.",
)
note(
    478,
    "The full model did not establish a benefit from the loop loss. Removing that term changed loop error by about 0.00005, with a paired interval for full minus reduced of −0.00013 to +0.00024. Accuracy alone had slightly lower speed error. The major gain under obstruction came after expanding the training conditions and changing the model.",
    72,
)
h(582, "Independent check on a different renderer")
compact(
    605,
    "Three older Blender clips were sampled at 12 Hz by composing two 24 Hz surface steps. Mean intensity error fell from 0.02234 to 0.01057 in clean video, and from 0.10437 to 0.02821 under obstruction with adaptive selection. These are familiar scenes from the wider project.",
)
compact(
    683,
    "In one unreferenced flapping recording every view triggered a warning. The adaptive temporal SD was 0.0954 compared with 0.1940 from prepared DIS. Without a reference we cannot tell how much attenuation is appropriate.",
)
done()

start(7, "Optical flow", "Pixel accuracy and fast hands")
compact(
    119,
    "A separate small network combined four dense flow candidates and learned a scale adjustment. We compared displacement vectors with the visible reference on seven fixed frame pairs per trajectory. Lower endpoint error is better. Values use pixels per frame pair.",
)
h(186, "First 72 test motions")
table(
    200,
    ["Condition", "Stock DIS", "Fine DIS", "Learned blend"],
    [
        ["Clean", "0.278", "0.205", "0.172"],
        ["Sensor noise and JPEG", "0.394", "0.498", "0.257"],
        ["Camera and mask shifts", "0.291", "0.234", "0.239"],
        ["Blur, shadow and screen", "0.718", "0.853", "1.020"],
    ],
    [51, 317, 420, 557],
    height=22,
)
compact(
    331,
    "The blend reduced clean error by 38% and sensor error by 35%. It had access to silhouettes. Fine DIS narrowly won the moving-camera comparison with common camera compensation. The screen condition increased overall error for every motion, while fast-hand error improved.",
)
h(408, "A fallback protects quiet pixels at a cost")
compact(
    432,
    "After observing the failure we used a background texture check to switch to coarse silhouette flow. On the 72 confirmation motions under obstruction, mean endpoint error fell from 1.074 to 0.614, versus 0.781 for stock DIS. The rule activated for all 504 sampled pairs. The first 24 motions were inspected before extending to all 72.",
)
table(
    511,
    ["Under obstruction", "Blend", "Fallback", "Target"],
    [
        ["Near-static error, pixels", "0.924", "0.320", "Low"],
        ["Fast hand error, pixels", "2.434", "3.007", "Low"],
        ["Fast hand speed recovered", "88.1%", "53.1%", "100%"],
    ],
    [51, 333, 447, 558],
    height=22,
)
note(
    623,
    "A useful default for studying the hands is to retain both estimates and report their disagreement. The fallback favors still regions. Neither estimator can recover every occluded surface from a single view.",
    57,
)
compact(
    705,
    "Fast hands include visible palm and finger points moving more than two pixels per pair. The dense audit and the scalar experiment use the same motion seeds. Their counts do not add.",
)
done()

start(8, "Viewpoint", "When the correct answer changes")
compact(
    118,
    "Each confirmation motion was rendered again at three camera angles with identical body trajectories, timing, clothing and lighting parameters. The image below shows the same moment in one rocking trial. Only the camera azimuth changed.",
)
v = np.load(D / "views.npz")
for j, angle in enumerate(v["angles"]):
    x = 43 + 178 * j
    src = Image.fromarray(v["images"][1, j, :, :, ::-1])
    c.drawImage(ImageReader(src), x, H - 341, 170, 170)
    t(
        x,
        358,
        f"{angle:+d}°    /    {v['y'][1, j, 23, 0]:.4f} heights per second",
        9.2,
        "B",
        mute,
    )
h(396, "An error floor even with perfect training labels")
compact(
    418,
    "Suppose a rule must return one identical speed for the three angles. At each instant the median of the three reference speeds minimizes its mean absolute error. Even this idealized rule has error equal to one third of the range. The midpoint minimizes worst error at half the range.",
)
df = pd.read_csv(D / "viewpoints.csv")
torows = []
for k, title in [
    ("flap", "Flapping"),
    ("rock", "Rocking"),
    ("both", "Combined"),
    ("all", "All motions"),
]:
    g = df if k == "all" else df[df.task == k]
    torows.append(
        [title]
        + [
            f"{q:.5f}"
            for q in (g.mean_gap.mean(), g.oracle_mae.mean(), g.adaptive_mae.mean())
        ]
    )
table(
    484,
    ["Motion", "Mean angle range", "Invariant floor", "Adaptive error"],
    torows,
    [51, 298, 435, 558],
    height=21,
    em=(3,),
    size=10.3,
)
compact(
    611,
    "The adaptive estimate beat the common-value error floor on 60 of 72 trajectories. Mean error in flapping was just above the floor. These results use view-specific reference speeds. Each value is expressed in the height units of its own view.",
)
note(
    675,
    "Camera shake can be treated as an observation error when the target is speed relative to a fixed view. To compare the same anatomical motion across cameras, define a common physical target and collect a calibrated reference. Forcing projected speeds to coincide changes the quantity being measured.",
    65,
)
done()
start(9, "Human evidence", "What holds up on real recordings?")
compact(
    117,
    "SMM timing used 1,404 labeled bouts in 26 recordings from six people. Each person was held out in turn. Predictions adapted only to earlier events in the same recording. Duration error in distributional score fell from 4.238 to 3.752 seconds. A simple online baseline achieved 3.787 and won on gaps, next task and the rocking-frequency proxy. Long pauses remain underrepresented.",
)
compact(
    206,
    "For 100 Vicon arm raises from ten people, we learned normalized timing and drove a reduced-range shoulder controller. Relative to a cosine command, the held-person normalized excursion RMSE fell from 0.0754 to 0.0700. Seven of ten improved. A shoulder exercise cannot validate natural flapping.",
)
h(287, "95 external RGB trials from eight people")
compact(
    310,
    "UTD-MHAD pairs sit-to-stand, stand-to-sit and squat video with Kinect hip tracks and a thigh sensor. We compared timing as percentage points of each segmented trial. A common sequence of sample timestamps was unavailable. A difference of 7 points means 7% of trial duration.",
)
table(
    362,
    ["Video comparison", "Peak error vs hip", "Wearable center error"],
    [
        ["Original, classical flow", "7.03", "5.62"],
        ["Added shake and noise, uncorrected", "14.82", "—"],
        ["Same stress, camera correction", "7.09", "—"],
        ["Action prior from other people", "5.11", "3.82"],
        ["Frozen adaptive intensity", "—", "7.05"],
        ["Classical flow with fitted adjustment", "3.43", "2.17"],
    ],
    [51, 395, 558],
    height=20,
    size=10,
)
compact(
    523,
    "Camera correction reduced peak error by 7.74 points under stress, with a 95% participant bootstrap interval of 3.44 to 13.21. The two columns use separate targets and pipelines. The exploratory adjustments used a median signed lag for the hip and action-specific intercepts with a shared slope for the wearable. Both excluded the evaluated person.",
)
note(
    606,
    "The decisive remaining experiment is synchronized rocking and flapping with independent wrist and trunk references. Hold out people, recording sites and camera setups. Specify acceptable errors and minimum signal gain first. Score failure rates, timing, amplitude and repetition variability separately.",
    74,
)
jump(
    43,
    708,
    "UI-PRMD   /   Vicon and Kinect",
    "https://www.idahofallshighered.org/vakanski/ui-prmd.html",
)
jump(
    287,
    708,
    "UTD-MHAD   /   RGB, depth and inertial data",
    "https://personal.utdallas.edu/~kehtar/UTD-MHAD.html",
)
t(
    43,
    730,
    "Protocols, model comparisons and full tables are in human/, independent/, transfer/ and study_v2/.",
    9.4,
    "R",
    mute,
)
done()
c.save()
