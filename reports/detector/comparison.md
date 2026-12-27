Test images: 1400 | operating threshold conf=0.5, IoU=0.5

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | AP50 Bike | AP50 LTV | AP50 HTV | ms/img |
|---|---|---|---|---|---|---|---|---|---|
| fine-tuned | 0.949 | 0.721 | 0.930 | 0.914 | 0.921 | 0.951 | 0.937 | 0.960 | 26.7 |
| COCO baseline | 0.471 | 0.328 | 0.572 | 0.399 | 0.462 | 0.012 | 0.762 | 0.638 | 12.8 |

LTV/HTV mix-ups (fine-tuned, share of matched LTV+HTV boxes): 0.4%
