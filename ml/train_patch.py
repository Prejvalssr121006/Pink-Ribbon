"""Reproducible research only. Pass a directory with curated mini-MIAS lesion crops."""
import argparse, json, random, re, hashlib
from pathlib import Path
from PIL import Image, ImageOps
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
def get_model():
    blocks = []
    channels = 1
    for width in (8,12,16):
        blocks += [nn.Conv2d(channels,width,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        channels = width
    return nn.Sequential(*blocks,nn.Conv2d(16,16,3,padding=1),nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(16,1))

def metrics(scores, y):
    pos=[p for p,t in zip(scores,y) if t]
    neg=[p for p,t in zip(scores,y) if not t]
    tp=sum(p>=.5 for p in pos)
    tn=sum(p<.5 for p in neg)
    return dict(n=len(y),positive=len(pos),tp=tp,tn=tn,fp=len(neg)-tn,fn=len(pos)-tp,
        sensitivity=tp/len(pos),specificity=tn/len(neg),accuracy=(tp+tn)/len(y),
        auc=sum((p>q)+.5*(p==q) for p in pos for q in neg)/(len(pos)*len(neg)))

def go(args):
    seed=41
    rng=random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cases=[]; seen=set()
    for f in sorted(args.folder.glob('*.png')):
        m=re.fullmatch(r'mdb(\d+)_(benign|malignant)_cropped\.png',f.name,re.I)
        if not m: continue
        im=ImageOps.grayscale(Image.open(f)).resize((64,64),Image.Resampling.BILINEAR)
        digest=hashlib.sha256(im.tobytes()).hexdigest()
        assert digest not in seen, f'Duplicate pixels {f}'
        seen.add(digest)
        cases.append(((int(m[1])+1)//2,int(m[2].lower()=='malignant'),f.name,list(im.tobytes()),digest))
    assert len(cases)>=60, 'Too few verified crops'
    people=sorted({x[0] for x in cases})
    rng.shuffle(people)
    groups=[people[k::5] for k in range(5)]
    splits=[[i for i,x in enumerate(cases) if x[0] in g] for g in groups]
    print('Folds:',[(len(s),sum(cases[i][1] for i in s)) for s in splits],flush=True)
    x=torch.tensor([c[3] for c in cases],dtype=torch.float32,device=device).reshape(-1,1,64,64)/255
    x=(x-x.mean((2,3),keepdim=True))/x.std((2,3),unbiased=False,keepdim=True).clamp(min=.04)
    y=torch.tensor([c[1] for c in cases],device=device,dtype=torch.float32)
    def fit(train):
        model=get_model().to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        pos=y[train].sum()
        loss=nn.BCEWithLogitsLoss(pos_weight=(len(train)-pos)/pos)
        for epoch in range(25):
            model.train()
            order=rng.sample(train,len(train))
            for start in range(0,len(train),16):
                ids=order[start:start+16]
                batch=x[ids]
                if rng.random()<.5: batch=batch.flip(3)
                if rng.random()<.5: batch=batch.flip(2)
                batch=torch.rot90(batch,rng.randrange(4),(2,3))
                optimizer.zero_grad()
                value=loss(model(batch).flatten(),y[ids])
                value.backward()
                optimizer.step()
        return model.eval()
    scores=[None]*len(cases)
    fold_results=[]
    for fold,test in enumerate(splits):
        model=fit([i for i in range(len(cases)) if i not in test])
        with torch.no_grad():
            out=model(x[test]).flatten().sigmoid().tolist()
        for i,v in zip(test,out): scores[i]=v
        fold_results.append(metrics(out,y[test].tolist()))
        print('Fold',fold+1,fold_results[-1],flush=True)
    result=metrics(scores,y.tolist())
    model=fit(list(range(len(cases))))
    with torch.no_grad():
        fixture=torch.arange(4096,dtype=torch.float32,device=device).remainder(251).view(1,1,64,64)/255
        expected=model((fixture-fixture.mean())/fixture.std(unbiased=False)).sigmoid().item()
    result.update(folds=fold_results,patients=len(people),epoch=25)
    print('OOF:',result)
    weights=[dict(w=[round(v,8) for v in m.weight.flatten().tolist()],b=m.bias.tolist())
             for m in model if isinstance(m,(nn.Conv2d,nn.Linear))]
    out=dict(weights=weights,metrics=result,expected=expected,seed=seed)
    (ROOT/'dist/patch.json').write_text(json.dumps(out,separators=(',',':')))
    (ROOT/'ml/splits.json').write_text(json.dumps({key:[(cases[i][2],cases[i][4]) for i in ids]
        for key,ids in enumerate(splits)},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    go(p.parse_args())
