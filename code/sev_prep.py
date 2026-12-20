# Severstal (labelled Kaggle train set, 12,568 images): stratified 70/30 split into train/test, resize to 64x400
import json, cv2, numpy as np
from sklearn.model_selection import train_test_split
L = json.load(open('labels.json')); H, W = 64, 400
y = np.array([x['label'] for x in L])
tr, te = train_test_split(np.arange(len(L)), test_size=0.3, stratify=y, random_state=42)
part = np.empty(len(L), object); part[tr] = 'train'; part[te] = 'test'
idx, imgs = [], []
for i, x in enumerate(L):
    im = cv2.imread('hf/' + x['file'])
    imgs.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    idx.append(dict(part=part[i], file=x['file'], label=x['label']))
json.dump(idx, open('index.json', 'w')); np.save('imgs.npy', np.stack(imgs))
for p in ['train', 'test']:
    s = [x for x in idx if x['part'] == p]; print(p, len(s), sum(x['label'] for x in s))
