# Verification of the originally submitted results

- Split re-created identically: **True** (sizes {'train': 8393, 'test': 1799, 'validation': 1799})
- Table 5 (enhancement) max |difference| on re-run: 2.27e-13
- Table 6 (segmentation) max |difference| on re-run: 5.55e-17
- Table 7 (feature optimization) max |difference| on re-run: 0.00e+00
- Table 4 baseline values hard-coded in generate_paper.py: **True**

| Model | Epochs trained | Saved accuracy | Re-evaluated (neutrosophic) | (original images) | (histogram eq.) |
|---|---|---|---|---|---|
| swin_t | 1 | 1.0000 | 1.0000 | 1.0000 | 0.9138 |
| efficientnet_b0 | 1 | 1.0000 | 1.0000 | 0.7665 | 0.3802 |
| resnet18 | 1 | 0.9983 | 0.9983 | 0.8116 | 0.4186 |
| densenet121 | 1 | 0.9978 | 0.9978 | 0.9733 | 0.8360 |
| convnext_tiny | 1 | 0.9550 | 0.9550 | 0.9694 | 0.5053 |
| mobilenet_v3_small | 1 | 0.4603 | 0.4603 | 0.6342 | 0.3952 |
