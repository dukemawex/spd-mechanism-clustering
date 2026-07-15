"""NEXT STEP (implemented): Hard-concrete / L0 gates for crisp component specialization.

Motivation (from README): sigmoid causal-importance gates stay soft, so components don't
become cleanly on/off per feature, capping clustering recovery. Hard-concrete gates
(Louizos et al. 2018) give near-binary, differentiable gates with an L0-style penalty,
which should sharpen specialization and lift ARI.

We train an SPD decomposition of the TMS target with hard-concrete gates and compare
mechanism-recovery ARI against the soft-sigmoid baseline from the pilot.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

torch.manual_seed(0)
# --- TMS target (uneven, matches pilot) ---
NF,NH=5,2
class TMS(nn.Module):
    def __init__(s): super().__init__(); s.W=nn.Parameter(torch.randn(NF,NH)*0.1); s.b=nn.Parameter(torch.zeros(NF))
    def forward(s,x): h=x@s.W; return F.relu(h@s.W.t()+s.b)
def gen(B,p=0.05): m=(torch.rand(B,NF)<p).float(); return m*torch.rand(B,NF)
tms=TMS(); opt=torch.optim.Adam(tms.parameters(),lr=1e-2)
imp=(0.9**torch.arange(NF)).unsqueeze(0)
for _ in range(4000):
    x=gen(2048); ((imp*(tms(x)-x)**2).mean()).backward(); opt.step(); opt.zero_grad()

# --- Hard-concrete gate (Louizos et al. 2018) ---
class HardConcrete(nn.Module):
    def __init__(s, C, d_in, beta=2/3, gamma=-0.1, zeta=1.1):
        super().__init__(); s.beta,s.gamma,s.zeta=beta,gamma,zeta
        s.logalpha_net=nn.Sequential(nn.Linear(d_in,32),nn.ReLU(),nn.Linear(32,C))
        nn.init.constant_(s.logalpha_net[-1].bias, 1.0)
    def forward(s,x,sample=True):
        la=s.logalpha_net(x)
        if sample and s.training:
            u=torch.rand_like(la).clamp(1e-6,1-1e-6)
            sig=torch.sigmoid((torch.log(u)-torch.log(1-u)+la)/s.beta)
        else:
            sig=torch.sigmoid(la/s.beta)
        sbar=sig*(s.zeta-s.gamma)+s.gamma
        z=sbar.clamp(0,1)                      # hard-concrete gate ~ near-binary
        # L0 penalty = prob gate is non-zero
        l0=torch.sigmoid(la - s.beta*np.log(-s.gamma/s.zeta)).mean()
        return z, l0

class ROC(nn.Module):
    def __init__(s,d_in,d_out,C):
        super().__init__(); s.U=nn.Parameter(torch.randn(C,d_in)*0.1); s.V=nn.Parameter(torch.randn(C,d_out)*0.1)
        s.gate=HardConcrete(C,d_in)
    def full(s): return torch.einsum("ci,co->io",s.U,s.V)
    def forward(s,x):
        comp=torch.einsum("ci,co->cio",s.U,s.V); z,l0=s.gate(x)
        return torch.einsum("bc,bco->bo",z,torch.einsum("bi,cio->bco",x,comp)), z, l0

def decompose(C=20,steps=8000,l0c=1e-2):
    c1=ROC(NF,NH,C); c2=ROC(NH,NF,C)
    Wt=tms.W.detach(); b=tms.b.detach()
    opt=torch.optim.Adam(list(c1.parameters())+list(c2.parameters()),lr=1e-3)
    c1.train(); c2.train()
    for st in range(steps):
        x=gen(4096)
        with torch.no_grad(): tgt=F.relu((x@Wt)@Wt.t()+b)
        L_faith=((c1.full()-Wt)**2).mean()+((c2.full()-Wt.t())**2).mean()
        h,z1,l01=c1(x); h=h
        out,z2,l02=c2(F.relu(h) if False else h); out=F.relu(out+b)
        L_stoch=((out-tgt)**2).mean()
        loss=1e4*L_faith+L_stoch+l0c*(l01+l02)
        opt.zero_grad(); loss.backward(); opt.step()
    c1.eval(); c2.eval()
    return c1,c2

def evaluate(c1,c2):
    resp=np.zeros((NF,40))
    for f in range(NF):
        xf=torch.zeros(400,NF); xf[:,f]=torch.rand(400)
        with torch.no_grad():
            z1,_=c1.gate(xf,sample=False); h,_,_=c1(xf); z2,_=c2.gate(h,sample=False)
        resp[f]=torch.cat([z1,z2],1).mean(0).numpy()
    gt=resp.argmax(0); alive=np.where(resp.max(0)>0.05)[0]; gt_a=gt[alive]
    sel=(resp.max(0)/(resp.sum(0)+1e-9))
    spec=int((sel[alive]>0.5).sum())
    X=gen(4000)
    with torch.no_grad():
        z1,_=c1.gate(X,sample=False); h,_,_=c1(X); z2,_=c2.gate(h,sample=False)
    G=torch.cat([z1,z2],1).numpy()[:,alive]
    d=1-np.nan_to_num(np.corrcoef(G.T))
    if len(alive)<2: return 0.0,spec,len(alive)
    lab=AgglomerativeClustering(n_clusters=len(set(gt_a)),metric="precomputed",linkage="average").fit_predict(d)
    return round(adjusted_rand_score(gt_a,lab),3),spec,len(alive)

c1,c2=decompose()
ari,spec,alive=evaluate(c1,c2)
print(f"Hard-concrete/L0 gates: ARI={ari} specialized={spec}/{alive} alive")
print(f"(pilot soft-sigmoid baseline was ARI=0.53)")
json.dump({"l0_ari":ari,"specialized":spec,"alive":alive,"soft_baseline_ari":0.53},
          open("l0_results.json","w"),indent=2)
print("saved l0_results.json")
