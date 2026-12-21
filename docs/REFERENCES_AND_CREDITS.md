# Pocket3D (v9.8 · E01–E18) — Academic References, Open-Source Attribution & Credits

> **Project:** Pocket3D (`CP412704 — Artificial Intelligence Workshop II`, College of Computing, Khon Kaen University, Academic Year 2026s2)
> **Purpose:** Complete scholarly citation ledger, license audit, and component-level credit attribution for every research paper, open-source repository, pretrained checkpoint, and dataset used across Pocket3D E01–E10 (including WePocketModel, sand3d, Hunyuan3D-2mini, Z-Image-Turbo/mflux, SigLIP, Qwen2.5-Coder, Blender/bpy, xatlas, rembg, and Three.js).
> **Academic Integrity Statement:** All third-party datasets (including CC BY-NC 4.0 derived assemblies) are used strictly for non-commercial university coursework and academic research. Our `PocketVoxel` engine (`src/voxel_3d/pocket_voxel.py`) and verifier (`src/voxel_3d/verifier.py`) are clean-room NumPy/PyTorch implementations inspired by the published mathematical formulations cited below, with full author attribution.

---

## 1. Master Research & Open-Source Attribution Table (2024–2026)

| # | Work / Project | Authors & Affiliation | Venue / Year | Repo / Dataset / arXiv | License | Exact Contribution Adopted in PocketVoxel v7 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **BrickGPT** *(LegoGPT)* | Ava Pun, Kangle Deng, Ruixuan Liu, Deva Ramanan, Changliu Liu, Jun-Yan Zhu *(CMU)* | **ICCV 2025 Best Paper (Marr Prize)** | `AvaLovelace1/BrickGPT` · HF `AvaLovelace/StableText2Brick` · [arXiv:2505.05469](https://arxiv.org/abs/2505.05469) | MIT | Proves small LLMs (`1B–7B`) excel at structured block assembly when paired with **connectivity/support verification & rollback**. Inspired our `PocketVoxel` 3D connectivity graph verifier (`src/voxel_3d/verifier.py`) checking ground contact, connected components, and floating-island rejection during both inference and GRPO-RLVR. |
| 2 | **SuperDec** | Elisabetta Fedele, Boyang Sun, Leonidas Guibas, Marc Pollefeys, Francis Engelmann *(ETH Zurich, Stanford, Microsoft)* | **ICCV 2025 Oral** | `elisabettafedele/superdec` · [arXiv:2504.00992](https://arxiv.org/abs/2504.00992) | MIT | **Core Objaverse Auto-Distillation Engine:** Pretrained `normalized` Superquadric decomposition transformer ported to pure PyTorch MPS/CPU on Apple Silicon M4; decomposes colored Objaverse `.glb` point clouds into compact `8–28` Superquadrics and uses `assign_matrix` to transfer real per-part RGB colors automatically! |
| 3 | **SuperFit** | Aditya Ganeshan, Matheus Gadelha, Thibault Groueix, Zhiqin Chen, Siddhartha Chaudhuri, Vladimir G. Kim, Wang Yifan, Daniel Ritchie *(Brown Univ., Adobe Research)* | **CVPR 2026 Oral & Award Candidate (Top 1.8%)** | `BardOfCodes/superfit` · HF `bardofcodes/superfit-primitive-assemblies` · [arXiv:2512.09201](https://arxiv.org/abs/2512.09201) | Dataset: CC BY-NC 4.0 *(Academic Research)* | Inspired our clean-room **tapered/bent frustum (`superfrustum`)** primitive and residual coarse-to-fine part decomposition paradigm; precomputed academic benchmark assemblies (`PartObjaverse-Tiny` & `Toys4K`) studied and converted (with full provenance tags) for non-commercial academic SFT & evaluation. |
| 4 | **PrimitiveAnything** | Jingwen Ye, Yuze He, Yanning Zhou, Yiqin Zhu, Kaiwen Xiao, Yong-Jin Liu, Wei Yang, Xiao Han *(Tencent AIPD, Tsinghua Univ.)* | **SIGGRAPH 2025** | `PrimitiveAnything/PrimitiveAnything` · HF `hyz317/PrimitiveAnything` · [arXiv:2505.04622](https://arxiv.org/abs/2505.04622) | GPL-3.0 | Adopted **ambiguity-free canonical primitive parameterization** (`box/sphere/cylinder/cone` canonical orientation & normalized `[-1, 1]` bounds) and referenced their open demo/test benchmark shapes. |
| 5 | **ShapeLLM-Omni** | Junliang Ye, Zhengyi Wang, Ruowen Zhao, Shenghao Xie, Jun Zhu *(Tsinghua, ShengShu, PKU)* | **NeurIPS 2025 Spotlight** | `JAMESYJL/ShapeLLM-Omni` · [arXiv:2506.01853](https://arxiv.org/abs/2506.01853) | Apache-2.0 / Academic | Scientific reference establishing **`64³` voxel grids** as a strong structural target for 7B multimodal 3D LLMs; motivates why our Analytic Code-to-Voxel representation outperforms raw VQ-VAE on 16 GB laptops (full RGB color, `64³–128³–256³` resolution independence, live sliders, `~5.2 GiB` RAM vs 24 GB FP16 uncolored clay). |
| 6 | **TRELLIS.2** | Jianfeng Xiang, Xiaoxue Chen, Sicheng Xu, Ruicheng Wang, Zelong Lv, Yu Deng, Hongyuan Zhu, Yue Dong, Hao Zhao, Nicholas Jing Yuan, Jiaolong Yang *(Tsinghua, Microsoft Research)* | **arXiv 2025 / 2026** | `microsoft/TRELLIS.2` · [arXiv:2512.14692](https://arxiv.org/abs/2512.14692) | MIT | Reference for O-Voxel high-resolution sparse structured latents (`512³–1536³`), documenting hardware boundary (CUDA `spconv`/`nvdiffrast`, 24+ GB VRAM) vs Apple Silicon 16 GB. |
| 7 | **SparseFlex (TripoSF)** | Xianglong He, Zi-Xin Zou, Chia-Hao Chen, Yuan-Chen Guo, Ding Liang, Chun Yuan, Wanli Ouyang, Yan-Pei Cao, Yangguang Li *(VAST AI Research)* | **arXiv 2025** | `VAST-AI-Research/TripoSF` · [arXiv:2503.21732](https://arxiv.org/abs/2503.21732) | Apache-2.0 | Reference for arbitrary-topology sparse voxel modeling (`1024³`) and sparse surface-only extraction motivation. |
| 8 | **LL3M** | Sining Lu, Guan Chen, Nam Anh Dinh, Itai Lang, Ari Holtzman, Rana Hanocka *(University of Chicago)* | **arXiv 2025** | `threedle/ll3m` · [arXiv:2508.08228](https://arxiv.org/abs/2508.08228) | MIT / Academic | Validates multi-agent LLM 3D Python code synthesis paired with visual render critique and iterative code repair (aligned with our `WePM-4B` Mode J critic + `7B Coder` repair loop). |
| 9 | **VoxelCodeBench** | Yan Zheng, Florian Bordes *(Meta FAIR)* | **arXiv 2026** | `facebookresearch/voxelcodebench` · [arXiv:2604.02580](https://arxiv.org/abs/2604.02580) | Academic | Benchmark design methodology for evaluating LLM spatial reasoning via executable voxel code generation. |
| 10 | **sparse-cubes** | Philipp Schlegel & `navis-org` contributors | **Open Source** | `navis-org/sparse-cubes` | GPL-3.0 | Conceptual inspiration for sparse exposed-face surface extraction; our clean-room vectorized NumPy 6-neighbor culling + 2D Greedy Quad Meshing achieves 85–95% triangle reduction on M4 CPU (`0.03s` at `64³`, `0.15s` at `128³`). |
| 11 | **Analytic SDF Foundations** | Inigo Quilez (`sdSuperprim` / `sdSegment`) & Leonard Ritter / Paniq (`sdUberprim`) | **ShaderToy / Graphics Classics** | [iquilezles.org/articles/distfunctions](https://iquilezles.org/articles/distfunctions/) · [ShaderToy `MsVGWG`](https://www.shadertoy.com/view/MsVGWG) | MIT / Public Domain Classics | Foundational analytic signed-distance formulations for rounded boxes, capsules, and tapered/bent primitives. |
| 12 | **SigLIP** | Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer *(Google DeepMind)* | **ICCV 2023** | HF `google/siglip-base-patch16-224` · [arXiv:2303.15343](https://arxiv.org/abs/2303.15343) | Apache-2.0 | **PocketVoxel v8 Visual-Semantic Reward & Dataset Audit:** Frozen `~0.42 GB` BF16 vision-language encoder paired with our 25 ms pure-NumPy 4-view studio renderer (`fast_render.py`) + hard-negative margin (`visual_reward.py`), raising correlation vs E08 human QA from $\rho=-0.009$ to $\rho=+0.852$ ($p=0.0009$) and filtering out 1,230 unrecognizable blobs before SFT. |

---

## 2. Core Models, Datasets & Baselines Used Across Pocket3D (Phases 1–11 & v7)

| Asset / Model | Creators / Organization | Reference / Link | License | Role in Pocket3D |
| :--- | :--- | :--- | :--- | :--- |
| **WePocketModel 1.0 (WePM-2B / 4B)** | Course Foundation VLM (KKU CP412704) | Local MLX weights (`/Volumes/A/AI Workshop II/models/WePocketModel1.0-4B-MLX`) | Course / Research | Multimodal Vision Eye (2D→Blueprint), Mode E 256-d Neural RAG & Visual Similarity, Mode J Quality Critic & Router. |
| **Qwen2.5-Coder-7B-Instruct** | Qwen Team *(Alibaba Cloud)* | `Qwen/Qwen2.5-Coder-7B-Instruct` · [arXiv:2409.12186](https://arxiv.org/abs/2409.12186) | Apache-2.0 | Primary local 3D Python code synthesizer (fine-tuned via Lossless BF16 Runtime MLX rsLoRA + GRPO-RLVR, `~5.2 GiB` RAM on M4). |
| **Objaverse 1.0** | Matt Deitke et al. *(AllenAI)* | [arXiv:2212.08051](https://arxiv.org/abs/2212.08051) | ODC-By (metadata) / per-asset CC | Open-vocabulary 3D object meshes used as source geometry for `SuperDec` colored primitive distillation & real-mesh benchmarks. |
| **Cap3D** | Tiange Luo, Chris Rockwell, Honglak Lee, Justin Johnson *(Univ. of Michigan)* | [NeurIPS 2023 · arXiv:2306.07279](https://arxiv.org/abs/2306.07279) | MIT / Academic | Automated multi-view 3D captions linked to Objaverse UIDs (`Cap3D_automated_Objaverse_full.csv` / `objaverse_660k.sqlite`). |
| **Toys4K** | Stefan Stojanov, Anh Thai, James M. Rehg *(Georgia Tech)* | [CVPR 2021 · arXiv:2103.00050](https://arxiv.org/abs/2103.00050) | Academic Research | Source taxonomy (105 object/creature categories) behind SuperFit's CC BY-NC 4.0 derived primitive assemblies. |
| **PartObjaverse-Tiny** | Yunhan Yang et al. *(SAMPart3D)* | [arXiv:2411.07184](https://arxiv.org/abs/2411.07184) | Academic Research | 200-object curated part-annotated Objaverse subset used in SuperFit's textured primitive assembly benchmark. |
| **Sand3D / SimReady** | Course Parametric CAD Reference | Local workspace (`data/sand3d_simready`) | Course / Research | Phases 1–10 smooth parametric CAD baseline & RAG recipe corpus (`3,877` recipes). |
| **TripoSR** | Dmitry Tochilkin et al. *(Stability AI & Tripo)* | `VAST-AI-Research/TripoSR` · [arXiv:2403.02151](https://arxiv.org/abs/2403.02151) | MIT | Phase 7 Local Image-to-3D Mesh scientific baseline (`~5.7s` on M4). |
| **Hunyuan3D-2mini-turbo / 2.0-turbo / 2mv-turbo** | Tencent Hunyuan3D Team | `tencent/Hunyuan3D-2mini` · `tencent/Hunyuan3D-2` · `tencent/Hunyuan3D-2mv` · [arXiv:2501.12202](https://arxiv.org/abs/2501.12202) | Tencent Hunyuan Community License | Core local MPS 3D shape diffusion family (`E06`, `E10`, `E13–E15`, `E18` Smart Backbone Auto-Router: `0.6B` default + `1.1B` rigid electronics + `2mv` real multi-view option). |
| **SAM 2.1 (`sam2.1-hiera-tiny`)** | Nikhila Ravi et al. *(Meta FAIR)* | `facebook/sam2.1-hiera-tiny` · [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) | Apache-2.0 | **`E16` Vision-Guided Calibrated Multi-Mesh (`149 MB` MPS, `0.49s` load):** Lifts 2D semantic part masks onto 3D faces to calibrate monochrome flat-deck (`Keyboard 9.2/10`, `PCB 8.9/10`) and cross-section neck (`Umbrella 9.7/10`) multi-mesh splits. |
| **Z-Image-Turbo & `mflux`** | Tongyi-MAI / Filip Strand | `Tongyi-MAI/Z-Image-Turbo` · `filipstrand/mflux` | Apache-2.0 / MIT | E10 Pocket3D v9.5 local 4-bit MLX concept image generator and orthographic Back+Top img2img texture painter (`~11–18s` on M4). |
| **Apple MLX (`mlx` / `mlx-lm`)** | Apple Machine Learning Research | `ml-explore/mlx` · `ml-explore/mlx-lm` | MIT | Unified-memory Apple Silicon inference and Lossless Runtime BF16 LoRA deployment on MacBook Air M4 16 GB. |
| **Blender / Cycles (`bpy`), `trimesh`, `xatlas`, `rembg` (U²-Net)** | Blender Foundation · `mikedh` · `jpcy` · `danielgatis` | `blender.org` · `mikedh/trimesh` · `jpcy/xatlas` · `danielgatis/rembg` | GPL / MIT | Headless Cycles PBR rendering, Warm Blender CAD compilation, automated manifold/16K Rig-Ready `.fbx/.glb/.obj` prep, UV atlas unwrapping, and foreground matting. |
| **Three.js** | Ricardo Cabello (`mrdoob`) & contributors | `mrdoob/three.js` · `threejs.org` | MIT | Offline vendored WebGL PBR 3D studio viewport & side-by-side comparator on the interactive project page. |

---

## 3. Complete BibTeX Bibliography (Ready for Academic Report & Presentation)

```bibtex
@inproceedings{pun2025brickgpt,
  title     = {Generating Physically Stable and Buildable Brick Structures from Text},
  author    = {Pun, Ava and Deng, Kangle and Liu, Ruixuan and Ramanan, Deva and Liu, Changliu and Zhu, Jun-Yan},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {14798--14809},
  year      = {2025},
  note      = {Best Paper Award (Marr Prize)}
}

@inproceedings{fedele2025superdec,
  title     = {SuperDec: 3D Scene Decomposition with Superquadric Primitives},
  author    = {Fedele, Elisabetta and Sun, Boyang and Guibas, Leonidas and Pollefeys, Marc and Engelmann, Francis},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025},
  note      = {Oral Presentation}
}

@inproceedings{ganeshan2026superfit,
  title     = {Residual Primitive Fitting of 3D Shapes with SuperFrusta},
  author    = {Ganeshan, Aditya and Gadelha, Matheus and Groueix, Thibault and Chen, Zhiqin and Chaudhuri, Siddhartha and Kim, Vladimir G. and Yifan, Wang and Ritchie, Daniel},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {7404--7413},
  year      = {2026},
  note      = {Oral Presentation & Award Candidate}
}

@inproceedings{ye2025primitiveanything,
  title     = {PrimitiveAnything: Human-Crafted 3D Primitive Assembly Generation with Auto-Regressive Transformer},
  author    = {Ye, Jingwen and He, Yuze and Zhou, Yanning and Zhu, Yiqin and Xiao, Kaiwen and Liu, Yong-Jin and Yang, Wei and Han, Xiao},
  booktitle = {Proceedings of the Special Interest Group on Computer Graphics and Interactive Techniques Conference (SIGGRAPH)},
  pages     = {1--12},
  year      = {2025}
}

@inproceedings{ye2025shapellmomni,
  title     = {ShapeLLM-Omni: A Native Multimodal LLM for 3D Generation and Understanding},
  author    = {Ye, Junliang and Wang, Zhengyi and Zhao, Ruowen and Xie, Shenghao and Zhu, Jun},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  note      = {Spotlight, arXiv:2506.01853}
}

@article{xiang2025trellis2,
  title   = {Native and Compact Structured Latents for 3D Generation},
  author  = {Xiang, Jianfeng and Chen, Xiaoxue and Xu, Sicheng and Wang, Ruicheng and Lv, Zelong and Deng, Yu and Zhu, Hongyuan and Dong, Yue and Zhao, Hao and Yuan, Nicholas Jing and Yang, Jiaolong},
  journal = {arXiv preprint arXiv:2512.14692},
  year    = {2025}
}

@article{he2025sparseflex,
  title   = {SparseFlex: High-Resolution and Arbitrary-Topology 3D Shape Modeling},
  author  = {He, Xianglong and Zou, Zi-Xin and Chen, Chia-Hao and Guo, Yuan-Chen and Liang, Ding and Yuan, Chun and Ouyang, Wanli and Cao, Yan-Pei and Li, Yangguang},
  journal = {arXiv preprint arXiv:2503.21732},
  year    = {2025}
}

@article{lu2025ll3m,
  title   = {LL3M: Large Language 3D Modelers},
  author  = {Lu, Sining and Chen, Guan and Dinh, Nam Anh and Lang, Itai and Holtzman, Ari and Hanocka, Rana},
  journal = {arXiv preprint arXiv:2508.08228},
  year    = {2025}
}

@article{zheng2026voxelcodebench,
  title   = {VoxelCodeBench: Benchmarking 3D World Modeling Through Code Generation},
  author  = {Zheng, Yan and Bordes, Florian},
  journal = {arXiv preprint arXiv:2604.02580},
  year    = {2026}
}

@inproceedings{deitke2023objaverse,
  title     = {Objaverse: A Universe of Annotated 3D Objects},
  author    = {Deitke, Matt and Schwenk, Dustin and Salvador, Jordi and Weihs, Luca and Michel, Oscar and VanderBilt, Eli and Schmidt, Ludwig and Ehsani, Kiana and Kembhavi, Aniruddha and Farhadi, Ali},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {13142--13153},
  year      = {2023}
}

@inproceedings{luo2023cap3d,
  title     = {Scalable 3D Captioning with Pretrained Models},
  author    = {Luo, Tiange and Rockwell, Chris and Lee, Honglak and Johnson, Justin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023}
}

@inproceedings{stojanov2021toys4k,
  title     = {Using Shape to Categorize: Low-Shot Learning with an Explicit Shape Bias},
  author    = {Stojanov, Stefan and Thai, Anh and Rehg, James M.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {1798--1808},
  year      = {2021}
}

@article{hui2024qwen25coder,
  title   = {Qwen2.5-Coder Technical Report},
  author  = {Hui, Binyuan and Yang, Jian and Cui, Zeyu and Yang, Jiaxi and Liu, Dayiheng and Zhang, Lei and Liu, Tianyu and Zhang, Jiajun and Yu, Bowen and Lu, Keming and others},
  journal = {arXiv preprint arXiv:2409.12186},
  year    = {2024}
}

@article{tochilkin2024triposr,
  title   = {TripoSR: Fast 3D Object Reconstruction from a Single Image},
  author  = {Tochilkin, Dmitry and Pankratz, David and Liu, Zexiang and Huang, Zixuan and Letts, Adam and Li, Yangguang and Liang, Ding and Laforte, Christian and Jampani, Varun and Cao, Yan-Pei},
  journal = {arXiv preprint arXiv:2403.02151},
  year    = {2024}
}

@article{zhao2025hunyuan3d2,
  title   = {Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation},
  author  = {Zhao, Zibo and Lai, Zeqiang and Lin, Qingxiang and Zhao, Yunfei and Liu, Haolin and Yang, Shuhui and Feng, Yifei and Yang, Mingxin and Zhang, Sheng and Yang, Xianghui and others},
  journal = {arXiv preprint arXiv:2501.12202},
  year    = {2025}
}

@inproceedings{zhai2023siglip,
  title     = {Sigmoid Loss for Language Image Pre-Training},
  author    = {Zhai, Xiaohua and Mustafa, Basil and Kolesnikov, Alexander and Beyer, Lucas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {11975--11986},
  year      = {2023}
}

@inproceedings{wortsman2022wiseft,
  title     = {Robust Fine-Tuning of Zero-Shot Models},
  author    = {Wortsman, Mitchell and Ilharco, Gabriel and Kim, Jong Wook and Li, Mike and Kornblith, Simon and Roelofs, Rebecca and Lopes, Raphael Gontijo and Hajishirzi, Hannaneh and Farhadi, Ali and Namkoong, Hongseok and Schmidt, Ludwig},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {7959--7971},
  year      = {2022}
}

@article{ravi2024sam2,
  title   = {SAM 2: Segment Anything in Images and Videos},
  author  = {Ravi, Nikhila and Gabeur, Valentin and Hu, Yuan-Ting and Hu, Ronghang and Ryali, Chaitanya and Ma, Tengyu and Khedr, Haitham and R{\"a}dle, Roman and Rolland, Chloe and Gustafson, Laura and Mintun, Eric and Pan, Junting and Alwala, Kalyan Vasudev and Carion, Nicolas and Wu, Chao-Yuan and Girshick, Ross and Doll{\'a}r, Piotr and Feichtenhofer, Christoph},
  journal = {arXiv preprint arXiv:2408.00714},
  year    = {2024}
}
```
