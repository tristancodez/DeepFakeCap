# Fusion README

## Purpose
Fusion combines Spatial, rPPG, and Temporal outputs into one final decision score in range [0, 1].

## Where It Lives
- Service: `backend/app/services/fusion_inference.py`
- API route: `backend/app/api/v1/predict.py`
- Endpoint: `POST /api/v1/predict/fusion`

## Fusion Steps
1. Estimate clip-level quality cues.
2. Compute base gates for each module.
3. Run all modules and collect:
  - module score
  - module reliability
  - module status
4. Compute normalized weights from gates and reliability.
5. Final fused score = weighted average of module scores.
6. Final confidence = blend of weighted reliability, overall quality, and gate balance.

## Output
- `final_score`: fused fake probability in [0, 1].
- `final_confidence`: fused confidence in [0, 1].
- `decision`: `fake` if score >= 0.5 else `real`.
- `modules`: per-module report (`score`, `gate`, `reliability`, `weight`, `status`).
- `quality`: quality diagnostics (`blur`, `lighting`, `noise`, `motion`, `overall`).

## Robustness Features
- If one module fails, fusion does not crash.
- Failed module receives fallback values and near-zero influence through reliability.
- Logs include gate values, module weights, and final decision summary.

## Recommended Demo Interpretation
- Use `final_score` as main verdict.
- Use `modules` and `quality` fields as explanation evidence.
- Trust is highest when confidence is high and module agreement is strong.
