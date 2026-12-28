# Speed estimation - checks

## Synthetic camera (known speeds 30-120 km/h, 3 lanes, both directions)

| Box noise | Vehicles | Mean abs. error (homography) | Max abs. error | Mean abs. error (one m/px scale) | Naive near/far speed ratio |
|---|---|---|---|---|---|
| noise 0 px | 24 | 0.27 % | 0.33 % | 37.65 % | 4.86 |
| noise 1 px | 24 | 0.32 % | 1.0 % | 31.76 % | 3.31 |
| noise 2 px | 23 | 0.43 % | 1.78 % | 25.25 % | 3.77 |

## Steadiness on UA-DETRAC (CV of one vehicle's speed along its path, lower = steadier)

| Tracks | Vehicles | Median CV homography | Median CV pixels | Vehicles steadier with homography |
|---|---|---|---|---|
| annotated | 552 | 0.136 | 0.57 | 81 % |
| yolo_botsort | 585 | 0.129 | 0.545 | 80 % |
