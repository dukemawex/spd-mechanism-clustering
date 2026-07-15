"""The research contribution: automatically cluster SPD subcomponents into mechanisms,
WITHOUT ground truth, then validate against the known 5 TMS features.

Signals:
  H1 co-activation: correlation of gates g_c across a dataset (components that fire together)
  H2 feature-alignment: which input feature most drives each component's gate (via input attribution)
Then cluster and score with:
  - ARI/NMI vs ground-truth feature each component belongs to (toy-only validation)
  - intrinsic cluster-faithfulness (ablate cluster -> exactly one feature's recon degrades)
"""
import torch, torch.nn.functional as F, numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from tms_target import TMS, gen_batch
from spd_decompose import RankOneComponents

d = torch.load("spd_result.pt")
nf, nh = 5, 2
enc = RankOneComponents(nf, nh, 20); enc.load_state_dict(d["enc"])
dec = RankOneComponents(nh, nf, 20); dec.load_state_dict(d["dec"])
Wt, b = d["W"], d["b"]

# ---- collect gate activations over a dataset (single-feature probes to get clean ground truth) ----
torch.manual_seed(1)
N=4000
X = gen_batch(N, nf, p=0.05)
with torch.no_grad():
    ge = enc.gates(X)                 # [N, C] encoder gates
    h = enc(X)                        # hidden
    gd = dec.gates(h)                 # [N, C] decoder gates
G = torch.cat([ge, gd], dim=1).numpy()   # [N, 2C] all subcomponents

# ---- alive components only (mean gate above threshold) ----
# a component is 'alive' if it fires strongly on SOME inputs (high percentile), not on average
p95_g = np.percentile(G, 95, axis=0)
alive = np.where(p95_g > 0.1)[0]
Ga = G[:, alive]
print(f"total subcomponents: {G.shape[1]} | alive: {len(alive)}")

# ---- H2: attribute each alive component to the input feature that most drives its gate ----
# feed single-feature inputs, see which component gates light up
feat_response = np.zeros((nf, len(alive)))
for f in range(nf):
    xf = torch.zeros(200, nf); xf[:, f] = torch.rand(200)
    with torch.no_grad():
        gef = enc.gates(xf); hf = enc(xf); gdf = dec.gates(hf)
        Gf = torch.cat([gef, gdf], dim=1).numpy()[:, alive]
    feat_response[f] = Gf.mean(0)
gt_feature = feat_response.argmax(0)   # ground-truth feature per alive component
gt_strength = feat_response.max(0)

# ---- H1: co-activation correlation clustering (NO ground truth used) ----
C = np.corrcoef(Ga.T)
C = np.nan_to_num(C)
dist = 1 - C
n_clusters = nf   # in practice chosen by intrinsic score; here = known #features
cl = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average")
labels = cl.fit_predict(dist)

# ---- validation: does automated clustering match feature-attribution ground truth? ----
ari = adjusted_rand_score(gt_feature, labels)
nmi = normalized_mutual_info_score(gt_feature, labels)
print(f"\n=== RESULTS ===")
print(f"Automated co-activation clustering vs ground-truth feature assignment:")
print(f"  ARI = {ari:.3f}   NMI = {nmi:.3f}   (1.0 = perfect recovery)")

# ---- intrinsic cluster-faithfulness: ablate each cluster, measure per-feature recon damage ----
def recon_error_per_feature(ablate_alive_idx=None):
    xf_err=[]
    for f in range(nf):
        xf = torch.zeros(400, nf); xf[:, f] = torch.rand(400)
        with torch.no_grad():
            ge_ = enc.gates(xf)
            mask_e = torch.ones_like(ge_)
            if ablate_alive_idx is not None:
                for a in ablate_alive_idx:
                    if a < 20: mask_e[:, a] = 0
            h_ = enc(xf, mask=mask_e)
            gd_ = dec.gates(h_)
            mask_d = torch.ones_like(gd_)
            if ablate_alive_idx is not None:
                for a in ablate_alive_idx:
                    if a >= 20: mask_d[:, a-20] = 0
            out = F.relu(dec(h_, mask=mask_d) + b)
            tgt = F.relu((xf@Wt)@Wt.t()+b)
            xf_err.append(((out-tgt)**2).mean().item())
    return np.array(xf_err)

base = recon_error_per_feature()
print(f"\nCluster-faithfulness (ablate cluster -> which feature's recon breaks):")
cluster_hits=0
for c in range(n_clusters):
    comp_global = alive[labels==c]
    err = recon_error_per_feature(comp_global)
    damage = err - base
    worst = damage.argmax()
    # which gt feature does this cluster mostly consist of?
    feats = gt_feature[labels==c]
    dom = np.bincount(feats, minlength=nf).argmax()
    ok = (worst==dom)
    cluster_hits += ok
    print(f"  cluster {c}: {len(comp_global)} comps, dominant feature f{dom}, "
          f"ablation most damages f{worst} {'✓' if ok else '✗'}")
print(f"\nCluster-faithfulness: {cluster_hits}/{n_clusters} clusters cleanly map to one feature")

import json
json.dump({"ari":round(ari,3),"nmi":round(nmi,3),"alive":int(len(alive)),
           "n_features":nf,"cluster_faithfulness":f"{cluster_hits}/{n_clusters}"},
          open("cluster_results.json","w"), indent=2)
print("\nsaved cluster_results.json")
