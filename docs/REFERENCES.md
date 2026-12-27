# References

What this project uses or compares with. Papers that were only read are in [research.md](research.md).

## Networks

- J. Edstedt, D. Nordström, Y. Zhang, G. Bökman, J. Astermark, V. Larsson, A. Heyden, F. Kahl, M. Wadenbäck, M. Felsberg.
  *RoMa v2: Harder Better Faster Denser Feature Matching.* ECCV 2026. [arXiv:2511.15706](https://arxiv.org/abs/2511.15706).
  [Code](https://github.com/Parskatt/RoMaV2): MIT, except DINOv3.
- O. Siméoni, H. V. Vo, M. Seitzer, F. Baldassarre, M. Oquab, et al. *DINOv3.* 2025.
  [arXiv:2508.10104](https://arxiv.org/abs/2508.10104). [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
  Used inside RoMa v2 and the building detector.
- M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, et al. *DINOv2: Learning Robust Visual Features without
  Supervision.* 2023. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193). Apache-2.0. Starting point of the small encoder.
- X. Liu, X. Cheng, R. Wu, Z. Wang, S. Yan, M. Zhang, Y. Liu. *PiLoT v2: Pixel-to-Orthogonal Map Alignment for Free-view
  UAV Geo-localization.* 2026. [arXiv:2606.31098](https://arxiv.org/abs/2606.31098). Experiment 09 is an independent,
  reduced rebuild from the text.
- P. K. A. Vasu, J. Gabriel, J. Zhu, O. Tuzel, A. Ranjan. *MobileOne: An Improved One millisecond Mobile Backbone.* CVPR
  2023. [arXiv:2206.04040](https://arxiv.org/abs/2206.04040). Backbone of experiment 09.
- S. Yu, H. Guo, Z. Shi, Z. Zou. *LoRetta: A Foundation Model and Extensive Dataset for Global-Scale Remote Sensing Dense
  Image Matching.* IEEE TPAMI 2026. [doi:10.1109/TPAMI.2026.3759282](https://doi.org/10.1109/TPAMI.2026.3759282). Comparison only.
- P. Lindenberger, P.-E. Sarlin, M. Pollefeys. *LightGlue: Local Feature Matching at Light Speed.* 2023.
  [arXiv:2306.13643](https://arxiv.org/abs/2306.13643). Comparison only.
- D. DeTone, T. Malisiewicz, A. Rabinovich. *SuperPoint: Self-Supervised Interest Point Detection and Description.* CVPR
  Workshops 2018. [arXiv:1712.07629](https://arxiv.org/abs/1712.07629). Comparison only.
- X. Zhao, X. Wu, W. Chen, P. C. Y. Chen, Q. Xu, Z. Li. *ALIKED: A Lighter Keypoint and Descriptor Extraction Network via
  Deformable Transformation.* IEEE TIM 2023. [arXiv:2304.03608](https://arxiv.org/abs/2304.03608). Comparison only.
- [geobase/dinov3s-buildings](https://huggingface.co/geobase/dinov3s-buildings), CC BY 4.0. Building detector of experiment 07.

## Data

- G. Christie, N. Fendley, J. Wilson, R. Mukherjee. *Functional Map of the World.* CVPR 2018.
  [arXiv:1711.07846](https://arxiv.org/abs/1711.07846). Photos © DigitalGlobe, [non-commercial licence](FMOW_LICENSE.txt).
- W. Xu, Y. Yao, J. Cao, Z. Wei, C. Liu, J. Wang, M. Peng. *UAV-VisLoc: A Large-scale Dataset for UAV Visual Localization.*
  2024. [arXiv:2405.11936](https://arxiv.org/abs/2405.11936). CC BY 4.0. Final test of experiment 08.
- [OpenAerialMap](https://openaerialmap.org) contributors, credited one by one in
  [photo_sources.csv](../experiments/08_onboard_roma/photo_sources.csv) (training) and
  [world_sources.csv](../experiments/08_onboard_roma/world_sources.csv) (multi-country test).
- [OpenDroneMap Aukerman](https://github.com/OpenDroneMap/odm_data_aukerman), CC0.
- Aerial photos of the multi-country test: PDOK (CC BY 4.0), PNOA (CC BY 4.0 scne.es), © swisstopo, IGN France, ČÚZK, GURS, Digitaal
  Vlaanderen, and the survey offices of Bavaria, Lower Saxony, Baden-Württemberg, Hesse, Saxony and Berlin/Brandenburg.
- U.S. Geological Survey, The National Map orthoimagery, public domain.
- © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Contains modified Copernicus Sentinel data 2017.

## Software

[PX4](https://px4.io) (BSD-3-Clause), [Gazebo](https://gazebosim.org) (Apache-2.0), [OpenCV](https://opencv.org)
(Apache-2.0), [PyTorch](https://pytorch.org) (BSD-3-Clause). Tuning method after
[karpathy/autoresearch](https://github.com/karpathy/autoresearch).
