# D2 non-IID statistics

## Flights per depot and class

| depot | benign | gps_spoofing | replay | sensor_dropout | seal_tamper | total |
|---|---|---|---|---|---|---|
| 1 | 20 | 10 | 5 | 2 | 3 | 40 |
| 2 | 17 | 1 | 14 | 5 | 3 | 40 |
| 3 | 21 | 3 | 5 | 9 | 2 | 40 |
| 4 | 20 | 2 | 5 | 1 | 12 | 40 |
| 5 | 19 | 12 | 2 | 3 | 4 | 40 |

## Pairwise Jensen-Shannon divergence of class histograms (bits)

| depot | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 1 | 0.000 | 0.131 | 0.081 | 0.108 | 0.017 |
| 2 | 0.131 | 0.000 | 0.066 | 0.124 | 0.197 |
| 3 | 0.081 | 0.066 | 0.000 | 0.140 | 0.099 |
| 4 | 0.108 | 0.124 | 0.140 | 0.000 | 0.131 |
| 5 | 0.017 | 0.197 | 0.099 | 0.131 | 0.000 |

Mean pairwise JS = 0.109 bits (min 0.017, max 0.197).
