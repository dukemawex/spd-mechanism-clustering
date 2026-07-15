"""SPD-style decomposition of the TMS target (faithful to Bushnaq/Braun/Sharkey 2506.20790):
- Replace target weight W [in,out] with C rank-one subcomponents: sum_c g_c * (u_c v_c^T)
- Learn per-subcomponent causal-importance gate g_c(x) via a small MLP on the input
- Train with: faithfulness (sum of all components == target), stochastic reconstruction
  (randomly mask components by their importance; output must match target), and importance
  minimality (L_p penalty pushing gates to 0). This is the SPD recipe adapted to TMS.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from tms_target import TMS, gen_batch, train_tms

class RankOneComponents(nn.Module):
    """Decompose one Linear weight W:[d_in,d_out] into C rank-one (u_c v_c^T) with CI gate."""
    def __init__(self, d_in, d_out, C, ci_hidden=32):
        super().__init__()
        self.C, self.d_in, self.d_out = C, d_in, d_out
        self.U = nn.Parameter(torch.randn(C, d_in) * 0.1)   # left vectors
        self.V = nn.Parameter(torch.randn(C, d_out) * 0.1)  # right vectors
        # causal-importance function: input activations -> gate per component in [0,1]
        self.ci = nn.Sequential(nn.Linear(d_in, ci_hidden), nn.ReLU(), nn.Linear(ci_hidden, C))
        nn.init.constant_(self.ci[-1].bias, 2.0)  # start gates open (~0.88) to avoid collapse
    def gates(self, x):                       # x:[B,d_in] -> g:[B,C] in [0,1]
        return torch.sigmoid(self.ci(x))
    def component_matrices(self):             # [C, d_in, d_out]
        return torch.einsum("ci,co->cio", self.U, self.V)
    def full_weight(self):                    # sum of all components: [d_in,d_out]
        return torch.einsum("ci,co->io", self.U, self.V)
    def forward(self, x, mask=None):
        comp = self.component_matrices()      # [C,d_in,d_out]
        g = self.gates(x)                     # [B,C]
        if mask is not None: g = g * mask
        # y = sum_c g_c * (x @ (u_c v_c^T))
        xc = torch.einsum("bi,cio->bco", x, comp)   # [B,C,d_out]
        return torch.einsum("bc,bco->bo", g, xc)

def decompose_tms(target: TMS, C=20, steps=9000, B=4096, p=0.05, seed=0,
                  coeff_faith=1e4, coeff_stoch=1.0, coeff_imp=1e-3, device="cpu"):
    torch.manual_seed(seed)
    nf, nh = target.n_features, target.n_hidden
    enc = RankOneComponents(nf, nh, C).to(device)   # decompose W (encode)
    dec = RankOneComponents(nh, nf, C).to(device)   # decompose W^T (decode)
    Wt = target.W.detach(); b = target.b.detach()
    opt = torch.optim.Adam(list(enc.parameters())+list(dec.parameters()), lr=1e-3)
    def target_fwd(x):
        h = x @ Wt; return F.relu(h @ Wt.t() + b)
    for s in range(steps):
        x = gen_batch(B, nf, p, device)
        # --- faithfulness: summed components must equal target weights ---
        L_faith = ((enc.full_weight()-Wt)**2).mean() + ((dec.full_weight()-Wt.t())**2).mean()
        # --- stochastic reconstruction: mask components ~Bernoulli(gate), match target ---
        with torch.no_grad(): tgt = target_fwd(x)
        ge = enc.gates(x)
        me = torch.bernoulli(ge.clamp(0,1)).detach() + ge - ge.detach()  # straight-through
        h = enc(x, mask=me)                        # [B, nh] hidden
        gd = dec.gates(h)
        md = torch.bernoulli(gd.clamp(0,1)).detach() + gd - gd.detach()
        out = F.relu(dec(h, mask=md) + b)
        L_stoch = ((out - tgt)**2).mean()
        # --- importance minimality: push gates toward 0 (L1) ---
        L_imp = ge.abs().mean() + gd.abs().mean()
        loss = coeff_faith*L_faith + coeff_stoch*L_stoch + coeff_imp*L_imp
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 1500 == 0:
            print(f"  step {s:5d} | faith {L_faith.item():.2e} stoch {L_stoch.item():.4f} imp {L_imp.item():.4f}")
    return enc, dec

if __name__ == "__main__":
    print("Training TMS target...")
    m, _ = train_tms(seed=0)
    print("Decomposing with SPD...")
    enc, dec = decompose_tms(m)
    # save
    torch.save({"enc":enc.state_dict(),"dec":dec.state_dict(),
                "W":m.W.detach(),"b":m.b.detach()}, "spd_result.pt")
    print("saved spd_result.pt")
