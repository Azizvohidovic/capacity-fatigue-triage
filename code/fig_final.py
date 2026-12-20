# Final figures for the revised manuscript (static, print, 300 dpi).
import json, sys, cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, 'code')
from phase1 import Planner, POOLED, TEST
plt.rcParams.update({'font.family': 'serif', 'font.size': 9.5, 'axes.titlesize': 10, 'axes.labelsize': 9.5, 'legend.fontsize': 8.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'xtick.color': '#444444', 'ytick.color': '#444444', 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 1.6})
INK, INK2 = '#191919', '#666666'
POL = {  # fixed categorical order (reference palette, light mode); two-way is the neutral reference
    'full': ('#257de0', 'o', 'Capacity- and fatigue-aware (proposed)'),
    'cap': ('#f47230', 's', 'Capacity-aware'),
    'topB': ('#00b894', '^', 'Threshold + nearest B% (simple baseline)'),
    'naive': ('#f2a600', 'v', 'Naive three-way'),
    'conformal': ('#ee7fac', 'D', 'Mondrian conformal'),
    'two': ('#8a8a8a', None, 'Single threshold (reference)')}
OUT = 'figs/'; import os; os.makedirs(OUT, exist_ok=True)
def save(fig, name):
    fig.savefig(OUT + name, dpi=300, bbox_inches='tight'); fig.savefig(OUT + name.replace('.png', '.pdf'), bbox_inches='tight'); plt.close(fig); print('saved', name)

# ---------------- F1 pipeline
fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
def box(x, y, w, h, t, fc='#f3f6fb', ec='#257de0'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=8.5, color=INK, wrap=True)
def arr(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1))
box(1, 27, 14, 9, 'Training split\n2,331 images\n(246 defective)')
box(20, 27, 17, 9, '5-fold stratified\ncross-fitting\n(ResNet-18 ×5)')
box(42, 27, 17, 9, 'Out-of-fold scores\n= calibration set\n(all 2,331 images)')
box(64, 25, 34, 13, 'Threshold search on calibration\nmin expected cost  C(β, α)\ncosts r, k · capacity B\noverflow rule · fatigue q(load)', fc='#fff6ef', ec='#f47230')
box(1, 5, 14, 9, 'Test split\n1,004 images\n(110 defective)')
box(19, 4, 19, 11, 'Scored by each\nfold model (never\ntrained on it)')
box(41, 4, 19, 11, 'Three-way decision\naccept · defer\n· reject with (β, α)')
box(63, 4, 18, 11, 'Simulated inspector\nreviews at most B;\naccuracy falls\nwith load')
box(84, 4, 15, 11, 'Expected cost,\npaired bootstrap\n(2,000\nresamples)')
for a in [(15, 31.5, 20, 31.5), (37, 31.5, 42, 31.5), (59, 31.5, 64, 31.5), (15, 9.5, 20, 9.5), (37, 9.5, 42, 9.5), (59, 9.5, 63, 9.5), (81, 9.5, 84, 9.5)]: arr(*a)
arr(28.5, 27, 28.5, 14.4); arr(81, 25, 52, 14.4)
ax.text(30, 20.5, 'fold models', fontsize=8, color=INK2); ax.text(70, 19.5, 'thresholds (β, α)', fontsize=8, color=INK2)
save(fig, 'F1_pipeline.png')

# ---------------- F2 samples (KSDD2 with masks + Severstal)
idx = json.load(open('index.json')); D = json.load(open('scores_cv.json'))
cal = {r['file']: r for r in D if r['split'] == 'cal'}; t0 = {r['file']: r for r in D if r['split'] == 'test_fold0'}
def load(f): im = cv2.imread(f)[:, :, ::-1]; gt = cv2.imread(f[:-4] + '_GT.png', 0); return im, gt
def overlay(im, gt):
    o = im.copy(); c, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, c, -1, (255, 60, 60), 2); return o
tr = [x for x in idx if x['part'] == 'train']; defs = sorted([x for x in tr if x['label'] == 1], key=lambda x: -x['defpx'])
hard = sorted([x for x in tr if x['label'] == 1], key=lambda x: cal[x['file']]['p'])
good = [x for x in tr if x['label'] == 0]
pick = [(good[0], 'Defect-free'), (good[40], 'Defect-free'), (defs[0], 'Large defect'), (defs[len(defs) // 2], 'Typical defect'),
        (defs[-1], f'Smallest defect\n({defs[-1]["defpx"]} px)'), (hard[0], f'Hardest defect\n(OOF score {cal[hard[0]["file"]]["p"]:.3f})')]
sev = json.load(open(os.environ.get('SEV_DIR', '../severstal') + '/' + 'index.json'))
sg = [x for x in sev if x['label'] == 0][:2]; sd = [x for x in sev if x['label'] == 1][:2]
fig = plt.figure(figsize=(7.2, 5.2)); gs = fig.add_gridspec(2, 6, height_ratios=[3.2, 1.6], hspace=.25, wspace=.08)
for j, (x, t) in enumerate(pick):
    a = fig.add_subplot(gs[0, j]); im, gt = load(x['file']); a.imshow(overlay(im, gt)); a.set_title(t, fontsize=8.5); a.axis('off')
for j, (x, t) in enumerate([(sg[0], 'Severstal: defect-free'), (sd[0], 'Severstal: defective'), (sg[1], 'Severstal: defect-free'), (sd[1], 'Severstal: defective')]):
    a = fig.add_subplot(gs[1, (j % 2) * 3:(j % 2) * 3 + 3]) if j < 2 else None
    if a is None: continue
    im = cv2.imread(os.environ.get('SEV_DIR', '../severstal') + '/' + 'hf/' + x['file'])[:, :, ::-1]; a.imshow(im); a.set_title(t, fontsize=8.5); a.axis('off')
fig.text(0.01, 0.97, '(a) KolektorSDD2 (ground-truth defect outlined)', fontsize=8); fig.text(0.01, 0.33, '(b) Severstal steel strip', fontsize=8)
save(fig, 'F2_samples.png')

# ---------------- F3 score distributions
p, y = POOLED; fig, ax = plt.subplots(figsize=(4.2, 3.0)); bins = np.logspace(-4, 0, 41)
ax.hist(p[y == 0], bins, color='#257de0', alpha=.8, label=f'Defect-free (n = {int((y == 0).sum())})', edgecolor='white', linewidth=.4)
ax.hist(p[y == 1], bins, color='#f47230', alpha=.85, label=f'Defective (n = {int((y == 1).sum())})', edgecolor='white', linewidth=.4)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Classifier score (out-of-fold, log scale)'); ax.set_ylabel('Products (log scale)')
Pl = Planner(*POOLED); b, a = Pl.plan(20, 0.1, 0.05, 1.0, 'full')
for v, l in [(b, 'β'), (a, 'α')]: ax.axvline(v, color=INK, ls='--', lw=.8); ax.text(v * 1.1, 900, l, color=INK)
ax.legend(fontsize=8, loc='upper center'); save(fig, 'F3_scores.png')

# ---------------- F4 Grad-CAM cases (fold-0 model; thresholds of scenario r=50, k=0.1, B=10%, phi=0.5)
H, W = 320, 128
m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, 1); m.load_state_dict(torch.load('cv_fold0.pt')); m.eval()
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225]); feats = {}
m.layer4.register_forward_hook(lambda mod, i, o: feats.__setitem__('a', o))
def gradcam(im):
    x = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) / 255.
    x = torch.tensor(((x - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32)
    cams = []
    for flip in (False, True):
        xx = x.flip(3) if flip else x; out = m(xx); A = feats['a']; g, = torch.autograd.grad(out[0, 0], A)
        c = torch.relu((g.mean((2, 3), keepdim=True) * A).sum(1))[0].detach()
        cams.append(c.flip(1) if flip else c)
    cam = cv2.resize(((cams[0] + cams[1]) / 2).numpy(), (im.shape[1], im.shape[0])); return cam / (cam.max() + 1e-9), None
b, a = Pl.plan(50, 0.1, 0.10, 0.5, 'full')
te = [x for x in idx if x['part'] == 'test']
def sel(cond, big=True):
    c = [x for x in te if cond(t0[x['file']]['p'], x['label'])]
    return (sorted(c, key=lambda x: -x['defpx'])[0] if big else c[len(c) // 2]) if c else None, len(c)
cases = [('Accepted\n(defect-free)', *sel(lambda s, l: s < b and l == 0, False)),
         ('Rejected\n(defective)', *sel(lambda s, l: s >= a and l == 1)),
         ('Deferred\n(defective)', *sel(lambda s, l: b <= s < a and l == 1)),
         ('Deferred\n(defect-free)', *sel(lambda s, l: b <= s < a and l == 0, False)),
         ('Missed defect\n(accepted)', *sel(lambda s, l: s < b and l == 1)),
         ('False alarm\n(rejected)', *sel(lambda s, l: s >= a and l == 0, False))]
fig, axs = plt.subplots(2, 6, figsize=(7.2, 5.4))
for j, (t, x, n) in enumerate(cases):
    for r_ in (0, 1): axs[r_, j].axis('off')
    if x is None: axs[0, j].set_title(t + '\n(none)', fontsize=8.5); continue
    im, gt = load(x['file']); cam, s = gradcam(im)
    axs[0, j].imshow(overlay(im, gt)); axs[0, j].set_title(f'{t}\nscore {t0[x["file"]]["p"]:.3f}\n(n = {n})', fontsize=8)
    axs[1, j].imshow(im); axs[1, j].imshow(cam, cmap='magma', alpha=.5)
fig.suptitle(f'Thresholds β = {b:.3f}, α = {a:.3f} (r = 50, k = 0.1, B = 10%, φ = 0.5); first fold model, test split; heat maps normalised per image', fontsize=8.5, y=.995)
save(fig, 'F4_gradcam.png')

# ---------------- F5 cost vs capacity (two overflow rules x three escape costs)
ph = pd.DataFrame(json.load(open('phase1.json'))); ph = ph[ph.calib == 'pooled']
fig, axs = plt.subplots(2, 3, figsize=(7.6, 5.4), sharex=True)
for i, mode in enumerate(['random_ship', 'priority_ship']):
    for j, r in enumerate([10, 20, 50]):
        ax = axs[i, j]; s = ph[(ph['mode'] == mode) & (ph.r == r) & (ph.k == 0.1) & (ph.phi == 1.0)].groupby(['policy', 'B']).cost.mean().unstack(0)
        for pk in ['two', 'naive', 'conformal', 'topB', 'cap', 'full']:
            c, mk, lab = POL[pk]
            ax.plot(s.index * 100, s[pk], color=c, marker=mk, ms=4 if mk else 0, ls='--' if pk == 'two' else '-', lw=1.2 if pk != 'full' else 2, label=lab, zorder=5 if pk == 'full' else 3)
        ax.set_xticks([2, 5, 10, 20]); ax.set_title(f'r = {r}' + ('' if i else ''), color=INK)
        if j == 0: ax.set_ylabel(('Overflow shipped at random' if i == 0 else 'Overflow: highest scores first') + '\nExpected cost per product')
        if i == 1: ax.set_xlabel('Capacity B (% of output)')
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(.5, -.06))
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'F5_cost_capacity.png')

# ---------------- F6 savings of the proposed rule vs single threshold, all 144 scenarios, with 95% CI
sets = [('KolektorSDD2 · ResNet-18', 'phase3.json'), ('KolektorSDD2 · EfficientNet-B0', 'effb0/phase3.json'),
        ('KolektorSDD2 · ConvNeXt-T', 'convnext/phase3.json'), ('Severstal (10% defective) · ResNet-18', os.environ.get('SEV_DIR', '../severstal') + '/' + 'prev_0.1/phase3.json')]
fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.4), sharey=True)
for ax, (t, f) in zip(axs.ravel(), sets):
    s = pd.DataFrame(json.load(open(f))); s = s[s['mode'] == 'random_ship'].sort_values('full_vs_two').reset_index(drop=True)
    sig = s.full_vs_two_lo > 0; x = np.arange(len(s))
    ax.vlines(x, s.full_vs_two_lo * 100, s.full_vs_two_hi * 100, color=np.where(sig, '#9ec5f0', '#d0d0d0'), lw=1)
    ax.scatter(x, s.full_vs_two * 100, s=6, color=np.where(sig, '#257de0', '#8a8a8a'), zorder=3)
    ax.axhline(0, color=INK, lw=.8); ax.set_title(f'{t}\nCI above zero: {sig.mean() * 100:.0f}% · below zero: {(s.full_vs_two_hi < 0).mean() * 100:.0f}% · median {s.full_vs_two.median() * 100:.1f}%', fontsize=8.5)
    ax.set_xticks([]); ax.set_xlabel('144 scenarios, sorted by saving')
for ax in axs[:, 0]: ax.set_ylabel('Saving vs single threshold (%)')
fig.tight_layout(); save(fig, 'F6_savings.png')

# ---------------- F7 capacity curves on test data with bootstrap bands
sh = json.load(open('phase4.json'))['shadow']
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=False)
for ax, r in zip(axs, [20, 50]):
    for col, phi in zip(['#257de0', '#f47230', '#00b894'], [0.0, 0.5, 1.0]):
        z = [x for x in sh if x['r'] == r and x['k'] == 0.1 and x['phi'] == phi]
        if not z: continue
        z = z[0]; B = np.array(z['B']) * 100
        ax.plot(B, z['test_cost'], color=col, label=f'φ = {phi}  saturation B* = {z["sat"] * 100:.0f}% (95% CI {z["sat_lo"] * 100:.0f}–{z["sat_hi"] * 100:.0f}%)')
        ax.plot(z['sat'] * 100, z['test_cost'][int(round(z['sat'] * 100)) - 1], marker='o', ms=6, color=col, mec='white', mew=1.5, zorder=5)
    ax.set_title(f'r = {r}, k = 0.1'); ax.set_xlabel('Inspector capacity B (% of output)'); ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=1)
axs[0].set_ylabel('Expected cost per product (test)')
fig.tight_layout(); save(fig, 'F7_capacity.png')

# ---------------- F8 conformal validity (valid per-fold split) and its deferral cost
cf = pd.DataFrame(json.load(open('phase4.json'))['conformal'])
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3))
pf = cf[cf.calib == 'perfold'].groupby('eps')
axs[0].plot([0, .1], [0, .1], color=INK2, ls='--', lw=.8, label='Target')
for col, mk, k, lab in [('#257de0', 'o', 'miss', 'Automated miss rate'), ('#f47230', 's', 'fr', 'Automated false-reject rate')]:
    mu = pf[k].mean(); axs[0].errorbar(mu.index * 100 / 100, mu, yerr=[mu - pf[k].min(), pf[k].max() - mu], color=col, marker=mk, ms=3.5, lw=1.2, capsize=2, label=lab)
axs[0].set_xlabel('Target error level ε'); axs[0].set_ylabel('Realised rate on test'); axs[0].legend(fontsize=8)
axs[0].set_title('Split conformal per fold model (mean, range of 5)')
for col, mk, cal_, lab in [('#257de0', 'o', 'perfold', 'Valid split (own fold, 49 defectives)'), ('#f47230', 's', 'pooled', 'Pooled out-of-fold (246 defectives)')]:
    g = cf[cf.calib == cal_].groupby('eps').defer.mean(); axs[1].plot(g.index, g * 100, color=col, marker=mk, ms=3.5, label=lab)
axs[1].set_xlabel('Target error level ε'); axs[1].set_ylabel('Products deferred on test (%)'); axs[1].legend(fontsize=8)
axs[1].set_title('Deferral needed to keep the guarantee')
fig.tight_layout(); save(fig, 'F8_conformal.png')
