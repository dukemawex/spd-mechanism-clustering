"""Compare clustering signals honestly: H1 (gate co-activation) vs H2 (feature-attribution
signature). Reuses the trained SPD result. Reports ARI/NMI for each on the same components."""
import torch, numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from tms_target import gen_batch
from spd_decompose import RankOneComponents

d=torch.load("spd_result.pt"); nf,nh=5,2
enc=RankOneComponents(nf,nh,20); enc.load_state_dict(d["enc"])
dec=RankOneComponents(nh,nf,20); dec.load_state_dict(d["dec"])

# per-component feature-attribution signature: response to each single-feature probe
def signatures():
    resp=np.zeros((nf,40))
    for f in range(nf):
        xf=torch.zeros(400,nf); xf[:,f]=torch.rand(400)
        with torch.no_grad():
            ge=enc.gates(xf); h=enc(xf); gd=dec.gates(h)
        resp[f]=torch.cat([ge,gd],1).mean(0).numpy()
    return resp   # [nf, 40] : column c = component c's response profile across features
resp=signatures()
gt=resp.argmax(0)                       # ground-truth feature per component
# only cluster components that respond to SOMETHING
alive=np.where(resp.max(0)>0.02)[0]
gt_a=gt[alive]
print(f"alive components: {len(alive)} / 40")

# H1: co-activation on a natural dataset
X=gen_batch(4000,nf,0.05)
with torch.no_grad():
    ge=enc.gates(X); h=enc(X); gd=dec.gates(h)
G=torch.cat([ge,gd],1).numpy()[:,alive]
C1=np.nan_to_num(np.corrcoef(G.T)); d1=1-C1

# H2: attribution-signature distance (cosine on the per-feature response columns)
S=resp[:,alive].T                        # [n_alive, nf]
S=S/ (np.linalg.norm(S,axis=1,keepdims=True)+1e-9)
d2=1-np.clip(S@S.T,-1,1)

def run(dist,name):
    cl=AgglomerativeClustering(n_clusters=nf,metric="precomputed",linkage="average")
    lab=cl.fit_predict(dist)
    ari=adjusted_rand_score(gt_a,lab); nmi=normalized_mutual_info_score(gt_a,lab)
    print(f"  {name:32s} ARI={ari:.3f}  NMI={nmi:.3f}")
    return ari,nmi

print("\n=== Clustering signal comparison (recover 5 TMS features) ===")
a1=run(d1,"H1: gate co-activation")
a2=run(d2,"H2: feature-attribution signature")

import json
json.dump({"alive":int(len(alive)),
           "H1_coactivation":{"ari":round(a1[0],3),"nmi":round(a1[1],3)},
           "H2_attribution":{"ari":round(a2[0],3),"nmi":round(a2[1],3)}},
          open("cluster_results.json","w"),indent=2)
print("\nsaved cluster_results.json")
