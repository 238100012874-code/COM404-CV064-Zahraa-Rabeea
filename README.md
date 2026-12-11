# COM404 — CV-064: Noise Removal

**Student:** Zahraa Rabeea Hussein — Morning Study
**Project Code:** CV-064
**Course:** COM404 Computer Vision — Al-Farabi University

## Problem
Low-cost cameras introduce image noise; compare Gaussian, Median, and Bilateral filters across parameter settings and noise types to pick the best option for noise removal, edge preservation, and speed.

## Dataset
- **Name:** BSDS500 test images
- **Source:** https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html
- **Setup:** 20 images with synthetic Gaussian and Salt-and-Pepper noise (seed=42), 3 settings per filter (9 settings per noise type).

## How to Run
pip install opencv-python scikit-image numpy pandas matplotlib
python cv064_noise_removal.py --data_dir BSR/BSDS500/data/images/test --out_dir results

## Results
- Best on Salt-and-Pepper (by PSNR): Median (k3)
- Best on Gaussian (by PSNR): Bilateral (d9_c50_s50)
- Tables, plots, and edge close-ups are stored in results/ (from results_final.zip).

## Report
Two-page PDF report: report/report.pdf

## AI Assistance
AI tools were used to assist with code organization, experiment setup, and text drafting, with code and results verified by the student. Dataset: BSDS500.