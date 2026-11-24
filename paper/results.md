# Simulated localization results (2026-11-23 21:50)

Start camera [0.571, 0.0, 0.225] m, tag at [0.986, 0.0, 0.049] m, 0.45 m ahead; pixel noise 1.0 px; initial error 25 cm in 20 random directions; tolerance 1 cm.

| condition | travel across / along axis | measurement | estimator | final error median (p90) | converged | time to converge (median) | EKF NEES |
|---|---|---|---|---|---|---|---|
| static | 0 / 0 cm | bearing+range | observer | 0.2 mm (0.7) | 100% | 2.4 s |  |
| static | 0 / 0 cm | bearing+range | ls_observer | 1.0 mm (1.5) | 100% | 1.9 s |  |
| static | 0 / 0 cm | bearing+range | ekf | 0.4 mm (0.8) | 100% | 0.7 s | 0.8 |
| static | 0 / 0 cm | bearing only | observer | 111.9 mm (221.2) | 5% | 1.6 s |  |
| static | 0 / 0 cm | bearing only | ls_observer | 111.9 mm (221.3) | 5% | 1.2 s |  |
| static | 0 / 0 cm | bearing only | ekf | 112.3 mm (221.9) | 5% | 0.0 s | 977.7 |
| lateral | 23 / 1 cm | bearing+range | observer | 0.2 mm (0.7) | 100% | 2.5 s |  |
| lateral | 23 / 1 cm | bearing+range | ls_observer | 1.1 mm (1.4) | 100% | 2.1 s |  |
| lateral | 23 / 1 cm | bearing+range | ekf | 0.4 mm (0.8) | 100% | 0.7 s | 0.8 |
| lateral | 23 / 1 cm | bearing only | observer | 111.4 mm (208.5) | 10% | 1.7 s |  |
| lateral | 23 / 1 cm | bearing only | ls_observer | 16.1 mm (28.0) | 30% | 4.7 s |  |
| lateral | 23 / 1 cm | bearing only | ekf | 50.7 mm (97.4) | 15% | 4.0 s | 246.6 |
| radial | 2 / 19 cm | bearing+range | observer | 0.2 mm (0.7) | 100% | 2.4 s |  |
| radial | 2 / 19 cm | bearing+range | ls_observer | 1.0 mm (1.6) | 100% | 1.9 s |  |
| radial | 2 / 19 cm | bearing+range | ekf | 0.4 mm (0.8) | 100% | 0.7 s | 0.8 |
| radial | 2 / 19 cm | bearing only | observer | 112.4 mm (220.2) | 5% | 1.6 s |  |
| radial | 2 / 19 cm | bearing only | ls_observer | 100.4 mm (194.7) | 5% | 1.2 s |  |
| radial | 2 / 19 cm | bearing only | ekf | 108.8 mm (187.6) | 5% | 0.0 s | 822.1 |
| active | 26 / 2 cm | bearing+range | observer | 0.5 mm (0.8) | 100% | 2.2 s |  |
| active | 26 / 2 cm | bearing+range | ls_observer | 0.9 mm (1.7) | 100% | 1.6 s |  |
| active | 26 / 2 cm | bearing+range | ekf | 0.4 mm (1.0) | 100% | 0.7 s | 0.9 |
| active | 26 / 2 cm | bearing only | observer | 66.3 mm (149.5) | 5% | 2.4 s |  |
| active | 26 / 2 cm | bearing only | ls_observer | 5.8 mm (12.9) | 80% | 7.1 s |  |
| active | 26 / 2 cm | bearing only | ekf | 4.4 mm (6.2) | 100% | 8.6 s | 6.1 |
