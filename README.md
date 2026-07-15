> Part of a 7-repo mechanistic-interpretability series by **Emmanuel Effiom Duke** ([duker.me](https://duker.me)) on automated mechanism clustering for Stochastic Parameter Decomposition (SPD). See the full write-up: *Specialization Is the Bottleneck* (paper).

---

# SPD Mechanism-Clustering Pilot — First Results

**By Emmanuel Effiom Duke** ([duker.me](https://duker.me)) · CPU pilot, 2026-07-15

Runnable pilot for the proposal *"Automated Mechanism Clustering for Stochastic Parameter Decomposition."* Everything here runs on CPU in a few minutes.

## What was built
1. **`tms_target.py`** — trains a Toy Model of Superposition (5 features → 2 hidden dims; Elhage et al. 2022). Ground-truth mechanisms = the 5 features.
2. **`spd_decompose.py`** — SPD-style decomposition (faithful to Bushnaq/Braun/Sharkey 2506.20790): each weight → 20 rank-one subcomponents with a learned causal-importance gate, trained with faithfulness + stochastic-masking reconstruction + importance minimality. Converges: faithfulness ~1e-15, stochastic recon ~0.
3. **`cluster_v2.py`** — the contribution: automatically cluster subcomponents into mechanisms **without ground truth**, then validate against the known 5 features.

## Result
| Clustering signal | ARI | NMI |
|---|---|---|
| **H1 — gate co-activation** | **0.53** | 0.47 |
| **H2 — attribution signature** | 0.46 | 0.38 |
| random baseline | 0.00 | 0.00 |

**Both automated signals recover real mechanism structure** (ARI ~0.5 vs 0.0 random) — SPD subcomponents *can* be grouped into ground-truth features without being told them. The gap from perfect (1.0) is itself informative: at this sparsity the components aren't cleanly one-feature-each, which is exactly the "clustering is the bottleneck" problem the SPD authors flagged.

![results](pilot_results.png)

## Honest limitations (and what they teach)
- **Gate sparsity is delicate.** Too much importance penalty → total gate collapse (all zero); too little → no specialization. There's a narrow band. This reproduces a known SPD training-stability issue and argues for **annealed / adaptive importance weighting** in future work.
- **Co-activation slightly beat attribution here** — opposite of my prior. Suggests fusing both signals (proposal H2) is the right next step, not picking one.
- Toy scale only; the real test is a multi-layer model where mechanisms span layers.

## Next steps
1. Anneal the importance coefficient to get crisp per-feature components (should push ARI toward 1.0).
2. Add the causal-interaction signal (double-ablation) and fuse with co-activation.
3. Move to the cross-layer toy model — the case manual clustering can't handle.
4. Package as `spd-cluster`, a companion to the Goodfire SPD repo.

## Run it
```bash
python3.10 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scikit-learn matplotlib
python spd_decompose.py   # trains TMS + SPD decomposition
python cluster_v2.py      # automated clustering + validation
```

## References
- Bushnaq, Braun, Sharkey (2025). *Stochastic Parameter Decomposition.* arXiv:2506.20790.
- Braun et al. (2025). *Attribution-based Parameter Decomposition.* arXiv:2501.14926.
- Elhage et al. (2022). *Toy Models of Superposition.* Anthropic.

---

## Implemented next step: hard-concrete / L0 gates
See `next_l0_gates.py`. Result: L0 gates increased specialized components (24/38) but ARI=0.28 (below the easy soft-sigmoid 0.53). Sharper gates help specialization, not this recovery metric — consistent with the series' specialization-bottleneck finding.
