---
title: TSL Sign CV Builder
emoji: 🤟
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

# TSL Sign CV Builder: Thai sign language, live in your browser

Pick a word, watch the example clip, and sign it to your webcam. The model guesses the sign
from your hand and body landmarks and shows its top 5.

- **Private:** MediaPipe Holistic and the model run in your browser. Your camera video is
  never uploaded.
- **Model:** CKD, a small 1D-CNN on MediaPipe keypoints, distilled from an ST-GCN, trained on
  the TSL-ONE-S dataset (184 isolated Thai signs). It recognises all 184 signs; 29 of them
  have an example clip here. No TSL-ONE-S videos or frames are included.
- **Tips:** stand so your shoulders and both hands are in view, in good light. Raise your
  hands to start a sign and lower them to finish it.

Code: https://github.com/KModel212/TSL-CVBuilder
