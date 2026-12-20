# Build index.json and cache resized images (uint8, 320x128) for KolektorSDD2
import os, json, cv2, numpy as np, sys
R = sys.argv[1] if len(sys.argv) > 1 else 'raw'; H, W = 320, 128
idx, imgs = [], []
for part in ['train', 'test']:
    for f in sorted(os.listdir(f'{R}/{part}')):
        if f.endswith('_GT.png') or 'copy' in f or not f.endswith('.png'): continue
        im = cv2.imread(f'{R}/{part}/{f}'); gt = cv2.imread(f'{R}/{part}/{f[:-4]}_GT.png', 0)
        defpx = int((gt > 0).sum())
        idx.append(dict(part=part, file=f'{R}/{part}/{f}', label=int(defpx > 0), h=im.shape[0], w=im.shape[1], defpx=defpx))
        imgs.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1])
json.dump(idx, open('index.json', 'w')); np.save('imgs.npy', np.stack(imgs))
for p in ['train', 'test']:
    s = [x for x in idx if x['part'] == p]; print(p, len(s), sum(x['label'] for x in s))
