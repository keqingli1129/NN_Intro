"""
LLM Pre-training, Part 3 - Prediction with softmax.

The network outputs one raw score ("logit") per token in its vocabulary.
Logits can be negative and don't sum to 1. Softmax turns them into probabilities:
    p_i = e^(logit_i) / sum_j e^(logit_j)
Every p_i lands between 0 and 1, and they all add up to exactly 1 (100%).
"""

import math
from pathlib import Path  # OS-independent file paths, for saving the plot

import matplotlib  # plotting library (already installed, see lesson 01)

matplotlib.use("Agg")                           # "Agg" = draw to image files instead of opening a window
import matplotlib.pyplot as plt  # the plotting interface (plt.bar, plt.savefig, ...)
import numpy as np  # numerical arrays, used here only to draw smooth curves

PLOTS = Path(__file__).parent / "plots"         # folder next to this script where images are saved
PLOTS.mkdir(exist_ok=True)                      # create it if it doesn't already exist

# Logits after the input "The cat sat on the" (the video's simplified 3-token table).
logits = {"mat": 3.2, "rug": 1.3, "moon": -2.1}

# Step 1: exponentiate each logit. e^x is always positive, and bigger scores grow much faster.
exps = {tok: math.exp(z) for tok, z in logits.items()}
# Step 2: add up all the exponentiated scores.
total = sum(exps.values())
# Step 3: divide each one by the total, so they share 100% between them.
probs = {tok: e / total for tok, e in exps.items()}

print("Softmax, step by step (input: 'The cat sat on the ...')")
print(f"{'token':<6} | {'logit':>6} | {'e^logit':>8} | {'probability':>11}")
for tok in logits:
    print(f"{tok:<6} | {logits[tok]:>6.1f} | {exps[tok]:>8.2f} | {probs[tok]:>10.1%}")
print(f"{'sum':<6} | {'':>6} | {total:>8.2f} | {sum(probs.values()):>10.1%}\n")


def softmax(scores):
    """Reusable softmax over a list of logits."""
    m = max(scores)                             # subtract the max first: doesn't change the answer
    exps = [math.exp(s - m) for s in scores]    # (e^(a-m)/e^(b-m) = e^a/e^b) but avoids overflow
    total = sum(exps)                           # for huge logits like 1000, where e^1000 = inf
    return [e / total for e in exps]


# The video's first list also had 'floor'. Adding a 4th option takes probability from the others.
tokens = ["mat", "rug", "floor", "moon"]
p = softmax([3.2, 1.3, 0.5, -2.1])
print("With 'floor' (logit 0.5) added:")
for t, pi in zip(tokens, p):
    print(f"  {t:<6} {pi:6.1%}")
print(f"  sum    {sum(p):6.1%}")
print(f"\nNumerically safe even for huge logits: softmax([1000, 999]) = "
      f"{[round(x, 4) for x in softmax([1000, 999])]}\n")

# Same probabilities, two different jobs:
print("TRAINING  : compare the probabilities to the true next token -> loss -> learn (Part 4).")
print("GENERATION: sample ONE token from the probabilities to write new text (Part 5).")

# ---------------------------------------------------------------------------
# Picture it, in three panels:
#   1. the raw logits (any size, any sign),
#   2. the probabilities softmax turns them into (all positive, sum to 100%),
#   3. what happens to all three probabilities as we slide ONLY the 'mat' logit.
# Panel 3 shows softmax is a competition: raising one logit steals probability from
# every other token, and p(mat) traces the same S-curve as sigmoid (lesson 11).
# ---------------------------------------------------------------------------
names = list(logits)                            # ['mat', 'rug', 'moon'], in the video's order
COLORS = {"mat": "#257de0", "rug": "#f47230", "moon": "#00b894"}  # one fixed color per token
GRAY, INK = "#666666", "#191919"                # reference lines/ticks, and text
bar_colors = [COLORS[t] for t in names]         # bars wear their token's color in every panel

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.8))  # one row, three panels

bars = ax1.bar(names, [logits[t] for t in names], color=bar_colors, width=0.5)  # panel 1: logits
ax1.axhline(0, color=GRAY, lw=0.8)              # zero line: logits can sit on either side
ax1.bar_label(bars, fmt="%+.1f", padding=3, color=INK, fontsize=9)  # the number on each bar
ax1.set_title("1. Logits (raw scores)", color=INK, fontsize=11)
ax1.set_ylabel("logit", color=GRAY)
ax1.set_ylim(-3, 4.2)

bars = ax2.bar(names, [probs[t] for t in names], color=bar_colors, width=0.5)  # panel 2: softmax
ax2.bar_label(bars, labels=[f"{probs[t]:.1%}" for t in names], padding=3, color=INK, fontsize=9)
ax2.set_title("2. softmax → probabilities (sum = 100%)", color=INK, fontsize=11)
ax2.set_ylabel("probability", color=GRAY)
ax2.set_ylim(0, 1.05)

z_mat = np.linspace(-6, 8, 301)                 # slide the 'mat' logit from -6 to 8
sweep = np.array([softmax([float(z), logits["rug"], logits["moon"]]) for z in z_mat])  # rows of [p_mat, p_rug, p_moon]
for i, t in enumerate(names):
    ax3.plot(z_mat, sweep[:, i], color=COLORS[t], lw=2, label=t)  # one curve per token
ax3.axvline(logits["mat"], color=GRAY, lw=0.8, ls="--")  # where 'mat' actually is (3.2)
ax3.annotate("mat = 3.2\n(panels 1–2)", (logits["mat"], 0.5), xytext=(3.5, 0.45), color=GRAY, fontsize=8)
ax3.set_title("3. Slide the 'mat' logit, others fixed", color=INK, fontsize=11)
ax3.set_xlabel("logit of 'mat'", color=GRAY)
ax3.set_ylabel("probability", color=GRAY)
ax3.set_ylim(-0.03, 1.05)
ax3.legend(frameon=False, fontsize=9, loc="center left")  # which curve is which token

for ax in (ax1, ax2, ax3):
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)  # faint horizontal grid, stays in the background
    ax.set_axisbelow(True)                      # draw the grid behind the bars
    ax.tick_params(colors=GRAY, labelsize=9)    # quiet tick labels
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)      # drop the box edges we don't need

fig.tight_layout()                              # stop titles and labels overlapping
fig.savefig(PLOTS / "10_softmax.png", dpi=120)  # write the image to disk
plt.close(fig)                                  # free the figure's memory
print(f"\nSaved {PLOTS / '10_softmax.png'}")
