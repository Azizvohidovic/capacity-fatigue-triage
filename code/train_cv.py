# 5-fold cross-fitting of ResNet-18 on the KolektorSDD2 training split.
# Out-of-fold scores -> calibration set ('cal', with fold id); each fold model also scores the test set.
import json, time, numpy as np, torch, torch.nn as nn, torchvision
from sklearn.model_selection import StratifiedKFold
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
import sys
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
NFOLD = int(sys.argv[2]) if len(sys.argv) > 2 else 5
BS, LR, WD, SEED = 32, 3e-4, 1e-4, 42
idx = json.load(open('index.json')); X = np.load('imgs.npy')            # N,320,128,3 uint8 RGB
tr = np.array([i for i, r in enumerate(idx) if r['part'] == 'train']); te = np.array([i for i, r in enumerate(idx) if r['part'] == 'test'])
y = np.array([r['label'] for r in idx])
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def batch(ids, aug=False):
    x = torch.from_numpy(X[ids]).permute(0, 3, 1, 2).float() / 255
    if aug:
        n = len(ids)
        f = torch.rand(n) < 0.5; x[f] = x[f].flip(3)                    # horizontal flip
        f = torch.rand(n) < 0.5; x[f] = x[f].flip(2)                    # vertical flip
        x = (x * torch.empty(n, 1, 1, 1).uniform_(0.8, 1.2)).clamp(0, 1)  # brightness
    return (x - MEAN) / STD

def model():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(512, 1); return m

@torch.no_grad()
def score(m, ids):
    m.eval(); out = []
    for i in range(0, len(ids), 64):
        x = batch(ids[i:i + 64])
        out.append(((torch.sigmoid(m(x)) + torch.sigmoid(m(x.flip(3)))) / 2).squeeze(1))
    return torch.cat(out).numpy()

recs = []; test_scores = []
skf = StratifiedKFold(NFOLD, shuffle=True, random_state=SEED)
for k, (a, b) in enumerate(skf.split(tr, y[tr])):
    ta, tb = tr[a], tr[b]; m = model()
    pos = y[ta].sum(); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(ta) - pos) / pos))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * int(np.ceil(len(ta) / BS)); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = np.random.default_rng(SEED + k)
    for ep in range(EPOCHS):
        m.train(); t0 = time.time(); perm = g.permutation(ta); tot = 0
        for i in range(0, len(perm), BS):
            ids = perm[i:i + BS]; opt.zero_grad()
            l = lossf(m(batch(ids, True)).squeeze(1), torch.tensor(y[ids], dtype=torch.float32))
            l.backward(); opt.step(); sch.step(); tot += l.item() * len(ids)
        print(f'fold {k} epoch {ep} loss {tot/len(perm):.4f} {time.time()-t0:.0f}s', flush=True)
    torch.save(m.state_dict(), f'cv_fold{k}.pt')
    po = score(m, tb); pt = score(m, te); test_scores.append(pt)
    from sklearn.metrics import roc_auc_score, average_precision_score as ap
    print(f'fold {k} OOF AUC {roc_auc_score(y[tb], po):.3f} AP {ap(y[tb], po):.3f} | TEST AUC {roc_auc_score(y[te], pt):.3f} AP {ap(y[te], pt):.3f}', flush=True)
    recs += [dict(split='cal', fold=k, file=idx[i]['file'], label=int(y[i]), p=float(p)) for i, p in zip(tb, po)]
    recs += [dict(split=f'test_fold{k}', file=idx[i]['file'], label=int(y[i]), p=float(p)) for i, p in zip(te, pt)]
    json.dump(recs, open('cv_partial.json', 'w'))
ens = np.mean(test_scores, 0)
recs += [dict(split='test', file=idx[i]['file'], label=int(y[i]), p=float(p)) for i, p in zip(te, ens)]
json.dump(recs, open('scores_cv.json', 'w'))
from sklearn.metrics import roc_auc_score, average_precision_score as ap
c = [r for r in recs if r['split'] == 'cal']
print('POOLED OOF AUC %.3f AP %.3f | ENSEMBLE TEST AUC %.3f AP %.3f' % (
    roc_auc_score([r['label'] for r in c], [r['p'] for r in c]), ap([r['label'] for r in c], [r['p'] for r in c]),
    roc_auc_score(y[te], ens), ap(y[te], ens)))
