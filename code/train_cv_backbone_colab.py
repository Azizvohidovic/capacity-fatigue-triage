# KolektorSDD2: 5-fold cross-fitting with an alternative backbone (EfficientNet-B0 or ConvNeXt-Tiny).
# Same protocol and fold assignment as train_cv.py (ResNet-18). Written for Google Colab with a GPU,
# but runs anywhere; output: scores_cv_<MODEL>.json in the same format as train_cv.py.
import os, json, time, zipfile, urllib.request, numpy as np, cv2, torch, torch.nn as nn, torchvision
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score as ap

MODEL = os.environ.get('MODEL', 'efficientnet_b0')     # or 'convnext_tiny'
EPOCHS, NFOLD, BS, LR, WD, SEED = 10, 5, 32, 3e-4, 1e-4, 42
H, W = 320, 128
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device:', dev)
torch.manual_seed(0); np.random.seed(0)

if not os.path.exists('raw/train'):
    urllib.request.urlretrieve('https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip', 'ksdd2.zip')
    zipfile.ZipFile('ksdd2.zip').extractall('raw')

idx, imgs = [], []
for part in ['train', 'test']:
    for f in sorted(os.listdir(f'raw/{part}')):
        if f.endswith('_GT.png') or 'copy' in f or not f.endswith('.png'): continue
        im = cv2.imread(f'raw/{part}/{f}'); gt = cv2.imread(f'raw/{part}/{f[:-4]}_GT.png', 0)
        idx.append(dict(part=part, file=f'raw/{part}/{f}', label=int((gt > 0).sum() > 0)))
        imgs.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1])
X = np.stack(imgs); y = np.array([r['label'] for r in idx])
tr = np.array([i for i, r in enumerate(idx) if r['part'] == 'train'])
te = np.array([i for i, r in enumerate(idx) if r['part'] == 'test'])
print('train', len(tr), y[tr].sum(), '| test', len(te), y[te].sum())

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def batch(ids, aug=False):
    x = torch.from_numpy(X[ids]).to(dev).permute(0, 3, 1, 2).float() / 255
    if aug:
        n = len(ids)
        f = torch.rand(n, device=dev) < 0.5; x[f] = x[f].flip(3)
        f = torch.rand(n, device=dev) < 0.5; x[f] = x[f].flip(2)
        x = (x * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)).clamp(0, 1)
    return (x - MEAN) / STD

def make_model():
    if MODEL == 'efficientnet_b0':
        m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    else:
        m = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 1)
    return m.to(dev)

@torch.no_grad()
def score(m, ids):
    m.eval(); out = []
    for i in range(0, len(ids), 64):
        x = batch(ids[i:i + 64])
        with torch.autocast(dev, enabled=dev == 'cuda'):
            p = (torch.sigmoid(m(x).float()) + torch.sigmoid(m(x.flip(3)).float())) / 2
        out.append(p.squeeze(1).cpu())
    return torch.cat(out).numpy()

recs, test_scores, t_all = [], [], time.time()
skf = StratifiedKFold(NFOLD, shuffle=True, random_state=SEED)
for k, (a, b) in enumerate(skf.split(tr, y[tr])):
    ta, tb = tr[a], tr[b]; m = make_model(); pos = y[ta].sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(ta) - pos) / pos, device=dev))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * int(np.ceil(len(ta) / BS)); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda'); g = np.random.default_rng(SEED + k)
    for ep in range(EPOCHS):
        m.train(); perm = g.permutation(ta); tot = 0
        for i in range(0, len(perm), BS):
            ids = perm[i:i + BS]; opt.zero_grad()
            with torch.autocast(dev, enabled=dev == 'cuda'):
                l = lossf(m(batch(ids, True)).squeeze(1).float(), torch.tensor(y[ids], dtype=torch.float32, device=dev))
            scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step(); tot += l.item() * len(ids)
        print(f'fold {k} epoch {ep} loss {tot/len(perm):.4f}')
    po, pt = score(m, tb), score(m, te); test_scores.append(pt)
    print(f'fold {k}: OOF AUC {roc_auc_score(y[tb], po):.3f} AP {ap(y[tb], po):.3f} | TEST AUC {roc_auc_score(y[te], pt):.3f} AP {ap(y[te], pt):.3f}')
    recs += [dict(split='cal', fold=k, file=idx[i]['file'], label=int(y[i]), p=float(p)) for i, p in zip(tb, po)]
    recs += [dict(split=f'test_fold{k}', file=idx[i]['file'], label=int(y[i]), p=float(p)) for i, p in zip(te, pt)]
ens = np.mean(test_scores, 0)
recs += [dict(split='test', file=idx[i]['file'], label=int(y[i]), p=float(p)) for i, p in zip(te, ens)]
json.dump(recs, open(f'scores_cv_{MODEL}.json', 'w')); print('done in %.1f min' % ((time.time() - t_all) / 60))
