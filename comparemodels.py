
import numpy as np
from common import *
import neuralnet as R

# 1. Load Labels and Model Configurations
y = R.yy
names = {
    "LR": ("oof_LR_default", "oof_LR_tuned"),
    "RF": ("oof_F_full_untested0", "oof_RF_tuned"),
    "NN": ("oof_M4_fullfeaturepanel", "oof_tuned_M4")
}

# 2. Generate Bootstrap Samples
rng = np.random.default_rng(0)
n = len(y)
B = [rng.integers(0, n, n) for _ in range(300)]

# 3. Define Accuracy Function
def hit(P):
    t1 = P.argmax(1) == y
    t3 = (np.argsort(-P, axis=1)[:, :3] == y[:, None]).any(1)
    return t1, t3

# 4. Load Model Predictions
H = {}
for k, (a, b) in names.items():
    for tag, f in [("def", a), ("tun", b)]:
        P = np.load(O + f"{f}.npy")
        H[(k, tag)] = hit(P)

# 5. Evaluate Default and Tuned Models
for k in names:
    for tag in ["def", "tun"]:
        t1, t3 = H[(k, tag)]
        print(k, tag, "top1 %.1f top3 %.1f" % (100 * t1.mean(), 100 * t3.mean()))
    d = H[(k, "tun")][1].astype(float) - H[(k, "def")][1]
    bs = [d[b].mean() * 100 for b in B]
    print(k, "tuned-default top3 diff %.2f CI %.2f..%.2f" % (d.mean() * 100, *np.percentile(bs, [2.5, 97.5])))

# 6. Compare Neural Network vs Logistic Regression
d = H[("NN", "def")][1].astype(float) - H[("LR", "def")][1]
bs = [d[b].mean() * 100 for b in B]
print("NN-LR top3 %.2f CI %.2f..%.2f" % (d.mean() * 100, *np.percentile(bs, [2.5, 97.5])))

# 7. Compare Neural Network vs Random Forest
d = H[("NN", "def")][1].astype(float) - H[("RF", "def")][1]
bs = [d[b].mean() * 100 for b in B]
print("NN-RF top3 %.2f CI %.2f..%.2f" % (d.mean() * 100, *np.percentile(bs, [2.5, 97.5])))
