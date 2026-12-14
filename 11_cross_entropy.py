"""
LLM Pre-training, Part 4 - Learning with cross-entropy loss ("surprise").

    loss = -log(probability the model gave to the CORRECT token)

Confident and right  -> small surprise -> small loss.
Unsure (or wrong)    -> big surprise   -> big loss.
Every other token's probability is ignored in the formula (but softmax ties them together).
"""

import math
from pathlib import Path  # OS-independent file paths, for saving the plot

import matplotlib  # plotting library (already installed, see lesson 01)

matplotlib.use("Agg")                           # "Agg" = draw to image files instead of opening a window
import matplotlib.pyplot as plt  # the plotting interface (plt.plot, plt.savefig, ...)
import numpy as np  # numerical arrays, used here only to draw smooth curves

PLOTS = Path(__file__).parent / "plots"         # folder next to this script where images are saved
PLOTS.mkdir(exist_ok=True)                      # create it if it doesn't already exist


def softmax(scores):
    m = max(scores)                             # stability trick from Part 3
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def log_softmax(scores):
    """log(softmax(scores)) computed directly: log p_i = z_i - log(sum_j e^z_j). Never takes log(0)."""
    m = max(scores)                             # same stability trick: shift so the biggest exponent is e^0
    log_total = m + math.log(sum(math.exp(s - m) for s in scores))  # "log-sum-exp" of the scores, done safely
    return [s - log_total for s in scores]      # log of a ratio = difference of logs, so no division and no log


def sigmoid(z):
    """Squash one logit (log-odds) into a probability: 1 / (1 + e^-z). The inverse of logit."""
    if z >= 0:                                  # positive z: e^-z is small, so this form can't overflow
        return 1 / (1 + math.exp(-z))           # the textbook formula
    e = math.exp(z)                             # negative z: e^z is small, so compute that instead
    return e / (1 + e)                          # same value, rewritten (multiply top and bottom by e^z)


def log_sigmoid(z):
    """log(sigmoid(z)) computed directly: sigmoid is softmax([z, 0])[0], so this is log_softmax for two classes. Never takes log(0)."""
    shift = min(z, 0)                           # z - max(z, 0): the same "subtract the biggest" trick as log_softmax
    return shift - math.log1p(math.exp(-abs(z)))  # e^-|z| is in (0, 1], so no overflow; log1p keeps tiny values accurate


def cross_entropy(p_correct):
    """Surprise: negative natural log of the probability assigned to the right answer."""
    return -math.log(p_correct)


# The two scenarios from the video.
print("Correct next token: 'mat'")
print(f"  good prediction, p(mat) = 86.6% -> loss = -ln(0.866) = {cross_entropy(0.866):.2f}  (low surprise)")
print(f"  bad prediction,  p(mat) =  1.0% -> loss = -ln(0.01)  = {cross_entropy(0.01):.2f}  (high surprise)\n")

# How the loss grows as confidence in the right answer falls.
print(f"{'p(correct)':>10} | {'loss':>6}")
for p in [0.99, 0.9, 0.5, 0.25, 0.1, 0.01, 0.001]:
    print(f"{p:>10.1%} | {cross_entropy(p):>6.2f}")
print("p = 100% gives loss 0; p -> 0 makes the loss shoot toward infinity.")
print(f"A model guessing uniformly over GPT-2's 50,257 tokens: loss = ln(50257) = {math.log(50257):.2f}\n")

# ---------------------------------------------------------------------------
# From loss to learning: the backprop starting point.
# For softmax + cross-entropy the gradient of the loss w.r.t. each logit is beautifully simple:
#     dLoss/dlogit_i = p_i - (1 if i is the correct token else 0)
# Correct token: p - 1 (negative) -> gradient descent RAISES its logit.
# Wrong tokens : p     (positive) -> gradient descent LOWERS their logits.
# ---------------------------------------------------------------------------
tokens = ["mat", "rug", "moon"]
logits = [3.2, 1.3, -2.1]
correct = 0                                     # index of 'mat'

probs = softmax(logits)
grads = [p - (1 if i == correct else 0) for i, p in enumerate(probs)]

# Check the formula numerically, exactly as we did for the chain rule in lesson 03.
h = 1e-6
numeric = []
for i in range(len(logits)):
    up = logits.copy(); up[i] += h               # nudge logit i up a little
    down = logits.copy(); down[i] -= h           # ... and down a little
    numeric.append((cross_entropy(softmax(up)[correct]) - cross_entropy(softmax(down)[correct])) / (2 * h))

print("Gradient of the loss w.r.t. each logit (p - one_hot):")
for t, g, n in zip(tokens, grads, numeric):
    print(f"  {t:<5} formula {g:+.4f}   numerical {n:+.4f}")

# Pretend the logits themselves are the knobs and take a few gradient-descent steps.
# In a real LLM these gradients keep flowing backward into billions of weights.
lr = 1.0
print("\nGradient descent on the logits (target 'mat'):")
for step in range(4):
    probs = softmax(logits)
    print(f"  step {step}: p(mat) = {probs[correct]:.1%}, loss = {cross_entropy(probs[correct]):.4f}")
    grads = [p - (1 if i == correct else 0) for i, p in enumerate(probs)]
    logits = [z - lr * g for z, g in zip(logits, grads)]

# ---------------------------------------------------------------------------
# Log of softmax: cross-entropy straight from the logits.
#     loss = -log(softmax(z)[correct]) = -(z_correct - logsumexp(z))
# Same number, but computed without ever forming a probability that could round to 0.
# This is why PyTorch's F.cross_entropy takes raw logits (it calls log_softmax internally).
# ---------------------------------------------------------------------------
logits = [3.2, 1.3, -2.1]                       # reset to the original scores
print("\nlog(softmax) vs log_softmax on normal logits:")
for t, a, b in zip(tokens, [math.log(p) for p in softmax(logits)], log_softmax(logits)):
    print(f"  {t:<5} log(softmax) {a:+.4f}   log_softmax {b:+.4f}")  # identical up to rounding
print(f"  loss for 'mat' = -log_softmax[mat] = {-log_softmax(logits)[correct]:.4f}")

extreme = [0.0, 1000.0]                         # model is absurdly confident in the WRONG token (index 1)
print("\nExtreme logits [0, 1000], correct token is index 0:")
print(f"  softmax gives p = {softmax(extreme)[0]}  (e^-1000 underflows to exactly 0)")
try:
    cross_entropy(softmax(extreme)[0])          # -log(0) -> math domain error
except ValueError as err:
    print(f"  -log(softmax) fails: {err}")
print(f"  -log_softmax       = {-log_softmax(extreme)[0]:.1f}  (finite, correct, and still has a gradient)")

# ---------------------------------------------------------------------------
# Log of sigmoid: the two-class version of the same idea.
#     sigmoid(z) = e^z / (e^z + e^0) = softmax([z, 0])[0]
#     log_sigmoid(z) = min(z, 0) - log(1 + e^-|z|)
# This is why PyTorch's BCEWithLogitsLoss takes raw logits instead of probabilities.
# ---------------------------------------------------------------------------
print("\nlog(sigmoid) vs log_sigmoid vs log_softmax([z, 0])[0]:")
for z in [2.0, -2.0, -30.0]:
    a = math.log(sigmoid(z))                    # the naive way: probability first, then log
    b = log_sigmoid(z)                          # the direct way
    c = log_softmax([z, 0.0])[0]                # same thing, as a two-class softmax
    print(f"  z = {z:+6.1f}: log(sigmoid) {a:+.4f}   log_sigmoid {b:+.4f}   log_softmax {c:+.4f}")

z = -1000.0                                     # model is absurdly sure the answer is "no", but it's "yes"
print(f"\nExtreme logit z = {z:.0f}, correct label is 1:")
print(f"  sigmoid gives p = {sigmoid(z)}  (e^-1000 underflows to exactly 0)")
try:
    cross_entropy(sigmoid(z))                   # -log(0) -> math domain error
except ValueError as err:
    print(f"  -log(sigmoid) fails: {err}")
print(f"  -log_sigmoid       = {-log_sigmoid(z):.1f}  (finite and correct)")

# ---------------------------------------------------------------------------
# Picture it: sigmoid and log-sigmoid side by side.
# Left : sigmoid squashes any logit into (0, 1); z = 0 means 50/50.
# Right: log_sigmoid hugs the line y = z for very negative z and y = 0 for positive z,
#        exactly the two pieces min(z, 0) - log(1 + e^-|z|) is built from.
# Two panels, not one chart with two y-axes: the curves live on very different scales.
# ---------------------------------------------------------------------------
BLUE, GRAY, INK = "#257de0", "#666666", "#191919"  # curve color, reference lines, text
zs = np.linspace(-8, 8, 401)                    # 401 evenly spaced logits from -8 to 8
sig = [sigmoid(float(z)) for z in zs]           # our own sigmoid, one logit at a time
log_sig = [log_sigmoid(float(z)) for z in zs]   # our own log_sigmoid, same logits

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))  # one row, two panels

ax1.axhline(0.5, color=GRAY, lw=0.8, ls="--")   # the 50% line
ax1.axvline(0, color=GRAY, lw=0.8, ls="--")     # z = 0
ax1.plot(zs, sig, color=BLUE, lw=2)             # the S-curve itself
ax1.plot([0], [0.5], "o", color=BLUE, ms=7)     # mark sigmoid(0) = 0.5
ax1.annotate("σ(0) = 0.5", (0, 0.5), xytext=(0.6, 0.38), color=INK, fontsize=9)
ax1.set_title("sigmoid(z) = 1 / (1 + e^-z)", color=INK, fontsize=11)
ax1.set_xlabel("logit z", color=GRAY)
ax1.set_ylabel("probability", color=GRAY)
ax1.set_ylim(-0.05, 1.05)

ax2.plot(zs, zs, color=GRAY, lw=0.8, ls="--")   # asymptote y = z (very negative z)
ax2.axhline(0, color=GRAY, lw=0.8, ls="--")     # asymptote y = 0 (very positive z)
ax2.plot(zs, log_sig, color=BLUE, lw=2)         # the log-sigmoid curve
ax2.annotate("y = z", (-6.5, -6.5), xytext=(-6.2, -7.6), color=GRAY, fontsize=9)
ax2.annotate("y = 0", (5, 0), xytext=(5, 0.35), color=GRAY, fontsize=9)
ax2.set_title("log_sigmoid(z) = min(z, 0) − log(1 + e^-|z|)", color=INK, fontsize=11)
ax2.set_xlabel("logit z", color=GRAY)
ax2.set_ylabel("log-probability", color=GRAY)
ax2.set_ylim(-8.5, 1)

for ax in (ax1, ax2):
    ax.grid(color="#e6e6e6", lw=0.6)            # faint grid so it stays in the background
    ax.tick_params(colors=GRAY, labelsize=8)    # quiet tick labels
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)      # drop the box edges we don't need

fig.tight_layout()                              # stop titles and labels overlapping
fig.savefig(PLOTS / "11_sigmoid.png", dpi=120)  # write the image to disk
plt.close(fig)                                  # free the figure's memory
print(f"\nSaved {PLOTS / '11_sigmoid.png'}")
