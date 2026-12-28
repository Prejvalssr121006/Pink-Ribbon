"""Paired CBIS-DDSM mass research. No public inference until a validated checkpoint exists."""
from pathlib import Path
from collections import defaultdict,Counter
from argparse import ArgumentParser
import csv,hashlib,random,json

def pair(path,partition):
    groups=defaultdict(list)
    dropped=Counter()
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            pid,side,view,idx,label=(row[k].strip() for k in ['patient_id','left or right breast','image view','abnormality id','pathology'])
            if not (pid.startswith('P_') and pid[2:].isdigit() and side in {'LEFT','RIGHT'} and view in {'CC','MLO'}):
                raise ValueError('Unexpected view or identifiers')
            groups[pid,side].append((view,idx,label))
    out=[]
    for (pid,side),items in sorted(groups.items()):
        if len({idx for _,idx,_ in items})!=1:
            dropped['multiple masses']+=1
            continue
        if sorted(v for v,_,_ in items)!=['CC','MLO']:
            dropped['incomplete or duplicate']+=1
            continue
        labels=set(label for _,_,label in items)
        if len(labels)!=1 or not labels.issubset({'MALIGNANT','BENIGN','BENIGN_WITHOUT_CALLBACK'}):
            dropped['inconsistent or unknown']+=1
            continue
        prefix=f'Mass-{partition}_{pid}_{side}_'
        out.append((pid,prefix+'CC.png',prefix+'MLO.png',int('MALIGNANT' in labels)))
    print(partition,'eligible',len(out),'excluded',dict(dropped))
    return out

def partitions(train,test):
    test_ids={r[0] for r in test}
    clean=[r for r in train if r[0] not in test_ids]
    val=lambda r:int(hashlib.sha256(r[0].encode()).hexdigest(),16)%5==0
    return [r for r in clean if not val(r)],[r for r in clean if val(r)],test

def network(pretrained):
    from torch import nn
    import torch
    from torchvision.models import efficientnet_b3,EfficientNet_B3_Weights
    class DualView(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT if pretrained else None)
            width=self.encoder.classifier[-1].in_features
            self.encoder.classifier=nn.Identity()
            self.encoder.requires_grad_(False)
            self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(2*width,1))
        def forward(self,cc,mlo):
            self.encoder.eval()
            return self.head(torch.cat([self.encoder(cc),self.encoder(mlo)],1)).flatten()
    return DualView()

def run(args,splits):
    import torch
    from PIL import Image,ImageOps
    from train_patch import metrics
    from torch.utils.data import DataLoader,Dataset
    torch.manual_seed(41)
    random.seed(41)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if args.smoke:
        dummy=torch.zeros(1,3,300,300,device=device)
        assert network(False).to(device).eval()(dummy,dummy).shape==(1,)
        print('Two-view forward pass OK. Random weights discarded.')
        return
    class Pairs(Dataset):
        def __init__(self,rows): self.rows=rows
        def __len__(self): return len(self.rows)
        def image(self,f):
            with Image.open(args.images/f) as im:
                if im.mode!='L': raise ValueError('Expected an 8-bit grayscale PNG')
                im=ImageOps.pad(im,(300,300),method=Image.Resampling.LANCZOS)
                x=torch.tensor(list(im.tobytes()),dtype=torch.float32).reshape(1,300,300)/255.
                return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        def __getitem__(self,i):
            _,cc,mlo,y=self.rows[i]
            return self.image(cc),self.image(mlo),float(y)
    digests=set()
    for rows in splits:
        assert {r[3] for r in rows}=={0,1}
        for _,cc,mlo,y in rows:
            for file in (cc,mlo):
                digest=hashlib.sha256((args.images/file).read_bytes()).hexdigest()
                if digest in digests: raise ValueError('Duplicate file '+file)
                digests.add(digest)
    train,val,test=[DataLoader(Pairs(rows),batch_size=4,shuffle=(i==0)) for i,rows in enumerate(splits)]
    model=network(True).to(device)
    opt=torch.optim.AdamW(model.head.parameters(),lr=.0005)
    criterion=torch.nn.BCEWithLogitsLoss()
    @torch.no_grad()
    def evaluate(loader):
        scores=[]; targets=[];model.eval()
        for cc,mlo,y in loader:
            scores.extend(model(cc.to(device),mlo.to(device)).sigmoid().tolist())
            targets.extend(y.tolist())
        return metrics(scores,targets)
    best=-1
    for epoch in range(12):
        model.train()
        for cc,mlo,y in train:
            opt.zero_grad()
            loss=criterion(model(cc.to(device),mlo.to(device)),y.float().to(device))
            loss.backward()
            opt.step()
        result=evaluate(val)
        if result['auc']>best:
            best=result['auc']
            weights={k:v.detach().clone() for k,v in model.head.state_dict().items()}
    model.head.load_state_dict(weights)
    args.out.mkdir(exist_ok=True,parents=True)
    torch.save(model.state_dict(),args.out/'paired.pt')
    stats=dict(validation_auc=best,test=evaluate(test))
    (args.out/'paired-evaluation.json').write_text(json.dumps(stats,indent=2))
    print(stats)
    if args.onnx:
        dummy=torch.zeros(1,3,300,300,device=device)
        torch.onnx.export(model.eval(),(dummy,dummy),args.out/'paired.onnx',opset_version=17,
                          input_names=['cc','mlo'],output_names=['logit'])

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('train_csv',type=Path)
    p.add_argument('test_csv',type=Path)
    p.add_argument('--images',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--onnx',action='store_true')
    p.add_argument('--out',type=Path,default=Path('research-output'))
    args=p.parse_args()
    splits=partitions(pair(args.train_csv,'Training'),pair(args.test_csv,'Test'))
    for name,rows in zip(('train','validation','test'),splits):
        print(name,len(rows),'pairs, positives',sum(r[-1] for r in rows))
    if args.images or args.smoke: run(args,splits)
