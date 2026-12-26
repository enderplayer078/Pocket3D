# Pocket3D (v12 · E01–E32) — Academic References, Open-Source Attribution & Credits

> **Project:** Pocket3D (`CP412704 — Artificial Intelligence Workshop II`, College of Computing, Khon Kaen University, Academic Year 2026s2)
> **Purpose:** Complete scholarly citation ledger, license audit, and component-level credit attribution for every research paper, open-source repository, pretrained checkpoint, and dataset used or surveyed across Pocket3D E01–E32 (including WePocketModel, sand3d, Hunyuan3D-2/2.1, TRELLIS-image-large, TRELLIS.2, StableDelight, Marigold-IID, MV-Adapter, Zero123++, TripoSG, PartCrafter, OmniPart, PartField, Hi3DGen, Direct3D-S2, Step1X-3D, TreeMeshGPT, BPT, MeshAnything V2, Orient-Anything, LayoutVLM, Holodeck, MIDI-3D, OpenThai2.1, Paxa PoopeyASR, Thonburian Whisper, MMS-TTS-Tha, F5-TTS Thai/MLX, UniRig, RigAnything, MagicArticulate, Puppeteer, Make-It-Animatable, `gait-motion`, `open-3d-skills`, MikkTSpace tangent-space baking, Quaternion SLERP, NVIDIA Nemotron 3.5 Super VL 120B / Lightning 30B / Nemotron 3 Nano Omni 30B & NVIDIA NIM Build API, Qwen4-35B-A3B, Z-Image-Turbo/mflux, SigLIP, Qwen2.5-Coder, Blender Cycles/AgX (`bpy` 5.2.5 LTS), xatlas, rembg, Kenney/Quaternius CC0 packs, and Three.js).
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
| 6 | **TRELLIS.2** | Jianfeng Xiang, Xiaoxue Chen, Sicheng Xu, Ruicheng Wang, Zelong Lv, Yu Deng, Hongyuan Zhu, Yue Dong, Hao Zhao, Nicholas Jing Yuan, Jiaolong Yang *(Tsinghua, Microsoft Research)* | **arXiv 2025 / 2026** | `microsoft/TRELLIS.2` · [arXiv:2512.14692](https://arxiv.org/abs/2512.14692) | MIT | **`E28` O-Voxel PBR Audit (`F24`):** Documented `≥24 GB` VRAM / `SM≥8.0` requirements & gated `RMBG-2.0`/`DINOv3` sub-models; pre-wired future A100 runner with ungated `camenduru/dinov3` mirror + `ZhengPeng7/BiRefNet`. |
| 6b | **TRELLIS (`TRELLIS-image-large`, 1.2B)** | Jianfeng Xiang, Zelong Lv, Sicheng Xu, Yu Deng, Ruicheng Wang, Bowen Zhang, Dong Chen, Xin Tong, Jiaolong Yang *(Microsoft Research, Tsinghua, USTC)* | **CVPR 2025** | `microsoft/TRELLIS` · HF `microsoft/TRELLIS-image-large` · [arXiv:2412.01506](https://arxiv.org/abs/2412.01506) | **MIT** | **`E28` Live Colab Pro Cloud Frontier Backbone (`0.97` Units, `T4 High-RAM` + pure-PyTorch `SubMConv3d` shim):** Generated `8/8` matched 2K UV `.glb`s (`6/8` Cloud wins vs Local M4) + `3/3` Cloud-Geometry + Local-M4 SAM 2.1/E19 PBR hybrids PASS `--require-pbr` (`trellis2_4b_external`). |
| 7 | **SparseFlex (TripoSF)** | Xianglong He, Zi-Xin Zou, Chia-Hao Chen, Yuan-Chen Guo, Ding Liang, Chun Yuan, Wanli Ouyang, Yan-Pei Cao, Yangguang Li *(VAST AI Research)* | **arXiv 2025** | `VAST-AI-Research/TripoSF` · [arXiv:2503.21732](https://arxiv.org/abs/2503.21732) | Apache-2.0 | Reference for arbitrary-topology sparse voxel modeling (`1024³`) and sparse surface-only extraction motivation. |
| 8 | **LL3M** | Sining Lu, Guan Chen, Nam Anh Dinh, Itai Lang, Ari Holtzman, Rana Hanocka *(University of Chicago)* | **arXiv 2025** | `threedle/ll3m` · [arXiv:2508.08228](https://arxiv.org/abs/2508.08228) | MIT / Academic | Validates multi-agent LLM 3D Python code synthesis paired with visual render critique and iterative code repair (aligned with our `WePM-4B` Mode J critic + `7B Coder` repair loop). |
| 9 | **VoxelCodeBench** | Yan Zheng, Florian Bordes *(Meta FAIR)* | **arXiv 2026** | `facebookresearch/voxelcodebench` · [arXiv:2604.02580](https://arxiv.org/abs/2604.02580) | Academic | Benchmark design methodology for evaluating LLM spatial reasoning via executable voxel code generation. |
| 10 | **sparse-cubes** | Philipp Schlegel & `navis-org` contributors | **Open Source** | `navis-org/sparse-cubes` | GPL-3.0 | Conceptual inspiration for sparse exposed-face surface extraction; our clean-room vectorized NumPy 6-neighbor culling + 2D Greedy Quad Meshing achieves 85–95% triangle reduction on M4 CPU (`0.03s` at `64³`, `0.15s` at `128³`). |
| 11 | **Analytic SDF Foundations** | Inigo Quilez (`sdSuperprim` / `sdSegment`) & Leonard Ritter / Paniq (`sdUberprim`) | **ShaderToy / Graphics Classics** | [iquilezles.org/articles/distfunctions](https://iquilezles.org/articles/distfunctions/) · [ShaderToy `MsVGWG`](https://www.shadertoy.com/view/MsVGWG) | MIT / Public Domain Classics | Foundational analytic signed-distance formulations for rounded boxes, capsules, and tapered/bent primitives. |
| 12 | **SigLIP** | Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer *(Google DeepMind)* | **ICCV 2023** | HF `google/siglip-base-patch16-224` · [arXiv:2303.15343](https://arxiv.org/abs/2303.15343) | Apache-2.0 | **PocketVoxel v8 Visual-Semantic Reward & Dataset Audit:** Frozen `~0.42 GB` BF16 vision-language encoder paired with our 25 ms pure-NumPy 4-view studio renderer (`fast_render.py`) + hard-negative margin (`visual_reward.py`), raising correlation vs E08 human QA from $\rho=-0.009$ to $\rho=+0.852$ ($p=0.0009$) and filtering out 1,230 unrecognizable blobs before SFT. |
| 13 | **StableDelight** *(built on StableNormal)* | Chongjie Ye, Lingteng Qiu, Xiaodong Gu, Qi Zuo, Yushuang Wu, Zilong Dong, Liefeng Bo, Yuliang Xiu *(Stable-X)* | **2024–2025** | `Stable-X/StableDelight` · HF `Stable-X/yoso-delight-v0-4-base` · [arXiv:2406.16864](https://arxiv.org/abs/2406.16864) | Apache-2.0 | **v10 `E19` Single-Step Specular Delighting (`3.31 GB`, fp16 MPS):** Removes baked studio highlights from 2D concept views prior to UV projection so Blender Cycles AgX PBR responds purely to physical lighting. |
| 14 | **Marigold-IID (Appearance & Lighting)** | Bingxin Ke, Kevin Qu, Tianfu Wang, Nando Metzger, Shengyu Huang, Bo Li, Anton Obukhov, Konrad Schindler *(ETH Zurich)* | **CVPR 2024 Oral / Journal 2025** | `prs-eth/Marigold` · HF `prs-eth/marigold-iid-appearance-v1-1` · [arXiv:2505.09358](https://arxiv.org/abs/2505.09358) | OpenRAIL++ *(Code: Apache-2.0)* | **v10 `E19` Intrinsic Image Decomposition (`~2.4 GB` fp16 safetensors via `diffusers`):** Predicts pixel-aligned **Albedo + Roughness + Metallicity** maps (InteriorVerse) fused with `E16` SAM 2.1 semantic part priors. |
| 15 | **MV-Adapter** | Zehuan Huang, Yuan-Chen Guo, Haoran Wang, Ran Yi, Lizhuang Ma, Yan-Pei Cao, Lu Sheng *(Beihang, VAST, SJTU)* | **ICCV 2025** | `huanngzh/MV-Adapter` · HF `huanngzh/mv-adapter` · [arXiv:2412.03632](https://arxiv.org/abs/2412.03632) | Apache-2.0 | **v10 `E19` Consistent Multi-View Feasibility (`SD2.1 <6–10 GB`):** Plug-and-play multi-view self-attention + Plücker camera conditioning evaluated locally to address `F18` cross-view conflict (without CUDA-only `CV-CUDA`). |
| 16 | **Hunyuan3D 2.1** | Tencent Hunyuan3D Team (Shuhui Yang, Mingxin Yang, Yifei Feng, et al.) | **arXiv 2025** | `Tencent-Hunyuan/Hunyuan3D-2.1` · HF `tencent/Hunyuan3D-2.1` · [arXiv:2506.15442](https://arxiv.org/abs/2506.15442) | Tencent Hunyuan 3D 2.1 Community License *(Excludes EU/UK/KR; `<1M MAU`)* | **v11 Roadmap PBR Backbone Survey (`14.91 GB`):** Open-weights shape (`10 GB` VRAM) + PBR texture (`21 GB` VRAM, `29 GB` total) reference; documented hardware & regional license constraints vs M4 16 GB. |
| 17 | **PartCrafter** | Yuchen Lin, Chenguo Lin, Panwang Pan, Honglei Yan, Yiqiang Feng, Yadong Mu, Katerina Fragkiadaki *(PKU, CMU)* | **NeurIPS 2025** | `wgsxm/PartCrafter` · HF `wgsxm/PartCrafter` · [arXiv:2506.05573](https://arxiv.org/abs/2506.05573) | MIT | **`E23` Local M4 MPS Plug-in Pilot (`partcrafter_mps_local`, `3.97 GB` diffusers):** Ported to Apple Silicon MPS under `<8 GiB` RAM (verified zero-code `E23 → E22` `local_prop_articulator` bridge); documented honest diagnostic negative `F22` (`98.0–98.7%` dominant-slot collapse at 512 tok/part + OOD PCB shredding). |
| 18 | **OmniPart** | Yunhan Yang, Yufan Zhou, Yuan-Chen Guo, Zi-Xin Zou, Yukun Huang, Ying-Tian Liu, Hao Xu, Ding Liang, Yan-Pei Cao, Xihui Liu *(HKU, VAST)* | **SIGGRAPH Asia 2025** | `HKU-MMLab/OmniPart` · HF `omnipart/OmniPart` · [arXiv:2507.06165](https://arxiv.org/abs/2507.06165) | MIT | **v11.5 Part-Aware 3D Roadmap (`3.01 GB`):** Semantic decoupling + structural cohesion over TRELLIS sparse latents for articulated/part-editable mesh generation. |
| 19 | **PartField** | Minghua Liu, Mikaela Angelina Uy, Donglai Xiang, Hao Su, Sanja Fidler, Nicholas Sharp, Jun Gao *(NVIDIA Research, UCSD)* | **ICCV 2025** | `nv-tlabs/PartField` · HF `mikaelaangel/partfield-ckpt` · [arXiv:2504.11451](https://arxiv.org/abs/2504.11451) | NVIDIA License *(Non-Commercial Research)* | **3D Feature-Field Segmentation Reference (`1.24 GB`):** Learns continuous 3D part feature fields across Objaverse meshes; surveyed as theoretical complement to `E16` SAM 2.1 lifting (CUDA `torch-scatter` + NVIDIA license). |
| 20 | **Orient-Anything** | Zehan Wang, Ziang Zhang, Tianyu Pang, Chao Du, Hengshuang Zhao, Zhou Zhao *(ZJU, Sea AI Lab, HKU)* | **ICML 2025** | `SpatialVision/Orient-Anything` · HF `Viglong/Orient-Anything` · [arXiv:2412.18605](https://arxiv.org/abs/2412.18605) | CC-BY-4.0 | **v10 `E20` Canonical Front-Orientation Estimator (`cropbaseEx03`, pure PyTorch MPS/CPU):** Predicts 3D azimuth/polar/in-plane angle distributions to canonicalize arbitrary `.glb` furniture before room layout placement. |
| 21 | **LayoutVLM** | Fan-Yun Sun, Weiyu Liu, Siyi Gu, Dylan Lim, Goutam Bhat, Federico Tombari, Manling Li, Nick Haber, Jiajun Wu *(Stanford, Google Research)* | **CVPR 2025** | `sunfanyunn/LayoutVLM` · [arXiv:2412.02193](https://arxiv.org/abs/2412.02193) | No SPDX on GH *(arXiv CC BY-NC-ND 4.0 — clean-room math adoption only)* | **v10 `E20` Differentiable Room Layout Inspiration & Week 04 Paper Study:** 5 spatial relations + Self-Consistent Decoding + 3D OBB Distance-IoU PGD (`PSA 58.8`, `+40.8` over I-Design); clean-room NumPy/PyTorch CPU implementation avoids CUDA `Rotated_IoU`. |
| 22 | **Holodeck** | Yue Yang, Fan-Yun Sun, Luca Weihs, et al. *(UPenn, Stanford, AI2)* | **CVPR 2024** | `allenai/Holodeck` · [arXiv:2312.09067](https://arxiv.org/abs/2312.09067) | Apache-2.0 | **Room Layout Baseline Reference:** LLM symbolic spatial constraint solver over AI2-THOR/Objaverse; documents discrete-search breakdown on dense scenes (`IB 8.1%`, `PSA 5.6`). |
| 23 | **MIDI-3D** | Zehuan Huang, Yuan-Chen Guo, Xingqiao An, Yunhan Yang, Yangguang Li, Zi-Xin Zou, Ding Liang, Xihui Liu, Yan-Pei Cao, Lu Sheng *(Beihang, VAST, HKU)* | **CVPR 2025** | `VAST-AI-Research/MIDI-3D` · HF `VAST-AI/MIDI-3D` · [arXiv:2412.03558](https://arxiv.org/abs/2412.03558) | Apache-2.0 | **Multi-Instance Scene Diffusion Reference (`5.07 GB`, `~30 GB` VRAM):** Single-image compositional 3D scene generator surveyed for future v12 cloud room extraction. |
| 24 | **Paxa PoopeyASR (50M)** | Pakorn Nathong, Phatrasek Jirabovonvisut, Chompakorn Chaksangchaichot *(Paxa Labs)* | **arXiv Dec 2026** | `paxalabs/paxa-poopeyasr` · HF `paxalabs/paxa-poopeyasr-50m` · [arXiv:2612.05198](https://arxiv.org/abs/2612.05198) | Code: Apache-2.0 · Weights: **CC BY-SA 4.0** *(Attribution: `"Paxa PoopeyASR by Paxa Labs"`)* | **v10 `E21` Ultra-Light Thai+EN+Isan Streaming ASR (`54.3 MB` INT8 ONNX, gated:auto):** 50.5M Syllable-Rate Encoder (`CER 13.33` offline / `13.84` streaming) with Word Boost & timestamps; pluggable `SpeechASRProvider`. |
| 25 | **UniRig** | Jia-Peng Zhang, Cheng-Feng Pu, Meng-Hao Guo, Yan-Pei Cao, Shi-Min Hu *(Tsinghua, VAST)* | **SIGGRAPH 2025 (ACM TOG)** | `VAST-AI-Research/UniRig` · HF `VAST-AI/UniRig` · [arXiv:2504.12451](https://arxiv.org/abs/2504.12451) | **MIT** | **`E29` Live Colab Pro Neural Auto-Rigger + Hot-Swap Proof (`unirig_external` on `RIG_REGISTRY`):** Executed `4/4` neural skeletons on T4 High-RAM via pure-PyTorch GPU shims (unlocking quadruped Elephant `28j` & radial Umbrella `51j`) + `4/4` local hybrid `--require-rig` PASS + live `POCKET3D_RIG_PROVIDER=unirig_external` E2E CLI proof (`0.142s`). |
| 26 | **RigAnything** | Isabella Liu, Zhan Xu, Wang Yifan, Hao Tan, Zexiang Xu, Xiaolong Wang, Hao Su, Zifan Shi *(UCSD, Adobe Research, Hillbot)* | **SIGGRAPH TOG 2025** | `Isabella98Liu/RigAnything` · HF `Isabellaliu/RigAnything` · [arXiv:2502.09615](https://arxiv.org/abs/2502.09615) | **Adobe Research License** *(Non-Commercial Academic Only)* | **Surveyed Template-Free Auto-Rigger (`2.34 GB`):** BFS autoregressive + diffusion joint predictor; excluded from commercial/M4 bundle due to hardcoded `cuda:0` and non-commercial Adobe license. |
| 27 | **MagicArticulate** | Chaoyue Song, Jianfeng Zhang, Xiu Li, Fan Yang, Yiwen Chen, Zhongcong Xu, Jun Hao Liew, Xiaoyang Guo, Fayao Liu, Jiashi Feng, Guosheng Lin *(NTU, ByteDance Seed)* | **CVPR 2025** | `Seed3D/MagicArticulate` · HF `Seed3D/MagicArticulate` · [arXiv:2502.12135](https://arxiv.org/abs/2502.12135) | Apache-2.0 | **Surveyed Articulation Transformer (`4.40 GB`):** Autoregressive skeleton + skinning benchmark (`Articulation-XL`); requires CUDA `flash-attn==2.6.3`. |
| 28 | **Puppeteer** | Chaoyue Song, Xiu Li, Fan Yang, Zhongcong Xu, Jiacheng Wei, Fayao Liu, Jiashi Feng, Guosheng Lin, Jianfeng Zhang *(NTU, ByteDance Seed, A\*STAR)* | **NeurIPS 2025 Spotlight** | `Seed3D/Puppeteer` · HF `Seed3D/Puppeteer` · [arXiv:2508.10898](https://arxiv.org/abs/2508.10898) | Apache-2.0 | **Surveyed Unified Rigging & Video-Guided Animation (`6.62 GB`):** Topology-aware joint attention + differentiable animation (`Articulation-XL2.0`); v11/v12 CUDA plugin (`flash-attn`+`pytorch3d`). |
| 29 | **Make-It-Animatable** | Zhiyang Guo, Jinxu Xiang, Kai Ma, Wengang Zhou, Houqiang Li, Ran Zhang *(USTC, Tencent)* | **CVPR 2025 Highlight** | `jasongzy/Make-It-Animatable` · HF `jasongzy/Make-It-Animatable` · [arXiv:2411.18197](https://arxiv.org/abs/2411.18197) | Code: MIT · Weights: Apache-2.0 | **Surveyed Fast Humanoid Auto-Rigger (`1.09 GB`/ckpt):** `<1s` Mixamo-compatible humanoid rigging + pose normalization; requires CUDA `torch-cluster` + `pytorch3d`. |
| 30 | **F5-TTS & F5-TTS-THAI** | Yushen Chen et al. *(SJTU)* · Thai FT: `VIZINTZOR` / `VYNCX` · MLX: Lucas Newman | **arXiv 2024 / 2025** | `SWivid/F5-TTS` · HF `VIZINTZOR/F5-TTS-THAI` · `lucasnewman/f5-tts-mlx` · [arXiv:2410.06885](https://arxiv.org/abs/2410.06885) | F5-TTS / `f5-tts-mlx`: MIT · `F5-TTS-THAI` weights: **CC-BY-4.0** | **v10 `E21` Local Flow-Matching TTS (`SpeechTTSProvider`):** Zero-shot voice synthesis (`model_1000000.pt` `1.35 GB` single-file download for Thai; `f5-tts-mlx` `398 MB` 8-bit MLX for EN). |
| 31 | **Solv3R** | Jeong-gi Kwak, Andrea Tagliasacchi, Sho Kagami, Yuki Ono, Kwang Moo Yi *(UBC, Wayve, SFU, UofT, Sony)* | **arXiv Nov 2026** | `ubc-vision/solv3r` · HF `jgkwak/solv3r` · [arXiv:2611.02857](https://arxiv.org/abs/2611.02857) | Code: Apache-2.0 · Weights: **NVIDIA Research-Only** | **v12 Multi-View Geometry Research Reference:** 3D Looped Transformer solving 128 views (`504×280`) in `1.23 GB` VRAM (outputs `.ply`/COLMAP; non-commercial academic reference only). |
| 32 | **Gated Delta Networks & Qwen4-35B-A3B** | Songlin Yang, Jan Kautz, Ali Hatamizadeh *(MIT, NVIDIA)* · Qwen Team *(Alibaba)* | **ICLR 2025 / Dec 2026** | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · HF `Qwen/Qwen4-35B-A3B` · `huggingface.co/blog/qwen4` | **Apache-2.0** | **Week 05 Course Foundation Model & v12 Multimodal Architect Roadmap:** 3:1 Gated DeltaNet + QSA (`¼` KV cache at 1M ctx), 256-expert MoE (`3.8B` active), `20.5B` PLE, MTP, and held-out GRPO checkpointing discipline matching Pocket3D `E05/E11`. |
| 33 | **TripoSG** | Yangguang Li, Zi-Xin Zou, Zexiang Liu, Dehu Wang, Yuan Liang, Zhipeng Yu, Xingchao Liu, Yuan-Chen Guo, Ding Liang, Wanli Ouyang, Yan-Pei Cao *(VAST AI Research)* | **arXiv Feb 2025** | `VAST-AI-Research/TripoSG` · HF `VAST-AI/TripoSG` · [arXiv:2502.06608](https://arxiv.org/abs/2502.06608) | **MIT** *(Note: demo `RMBG-1.4` & optional `diso` replaced with MIT `rembg` + `skimage`)* | **`E23` Local M4 MPS Opt-In Geometry Backbone (`triposg_mps_local`, `7.95 GB`, `7.84–7.95 GiB` RAM):** `1.5B` Rectified Flow SDF Transformer integrated with Pocket3D `2048px` UV baker (`3/3` `uv_ok=True`); standout rigid `PCB` geometry (`0.9308` IoU, 4 corner holes) and watertight `Robot` (`0.8891` IoU). |
| 34 | **Hi3DGen** | Chongjie Ye, Yushuang Wu, Ziteng Lu, Jiahao Chang, Xiaoyang Guo, Jiaqing Zhou, Hao Zhao, Xiaoguang Han *(Stable-X, CUHK-SZ, Tsinghua)* | **arXiv Mar 2025** | `Stable-X/Hi3DGen` · HF `Stable-X/trellis-normal-v0-1` · [arXiv:2503.22236](https://arxiv.org/abs/2503.22236) | **MIT** *(TRELLIS-derived)* | **v11 Colab Normal-Bridging Geometry Backbone (`2.65 GB`):** Bridges 2D RGB → `StableNormal` → TRELLIS normal DiT for sharp fine-detail geometry (`spconv` CUDA). |
| 35 | **Direct3D-S2** | Shuang Wu, Youtian Lin, Feihu Zhang, Yifei Zeng, Yikang Yang, Yajie Bao, Jiachen Qian, Siyu Zhu, Xun Cao, Philip Torr, Yao Yao *(DreamTech, NJU, Oxford)* | **NeurIPS 2025** | `DreamTechAI/Direct3D-S2` · HF `wushuang98/Direct3D-S2` · [arXiv:2505.17412](https://arxiv.org/abs/2505.17412) | **MIT** | **v11 Colab Gigascale `1024³` Geometry Backbone (`8.51 GB` repo):** Spatial Sparse Attention (SSA) over sparse `1024³` grids (`~24 GB` A100 VRAM, `torchsparse` CUDA). |
| 36 | **Step1X-3D** | Weiyu Li, Xuanyang Zhang, Zheng Sun, Di Qi, Hao Li, et al. *(StepFun AI)* | **arXiv May 2025** | `stepfun-ai/Step1X-3D` · HF `stepfun-ai/Step1X-3D` · [arXiv:2505.07747](https://arxiv.org/abs/2505.07747) | **Apache-2.0** | **v11 Colab Controllable Textured 3D Reference (`19.64 GB`, `27–29 GB` VRAM):** `1.3B` TSDF DiT + `3.5B` SDXL texture module with 2D→3D LoRA transfer and open 800K curated Objaverse/XL UID list. |
| 37 | **MeshAnything V2** | Yiwen Chen, Yikai Wang, Yihao Luo, Zhengyi Wang, Zilong Chen, Jun Zhu, Chi Zhang, Guosheng Lin *(NTU, Tsinghua, Tencent)* | **arXiv Aug 2024** | `buaacyw/MeshAnythingV2` · HF `Yiwen-ntu/MeshAnythingV2` · [arXiv:2408.02555](https://arxiv.org/abs/2408.02555) | **MIT** | **v11 Artist-Grade Topology Reference (`2.00 GB`, `350M`):** Adjacent Mesh Tokenization (AMT) generating clean artist meshes up to `1,600` faces (`flash-attn` CUDA). |
| 38 | **BPT** *(Blocked & Patchified Tokenization)* | Haohan Weng, Zibo Zhao, Biwen Lei, Xianghui Yang, Jian Liu, Zeqiang Lai, et al. *(Tencent Hunyuan)* | **CVPR 2025** | `Tencent-Hunyuan/bpt` · HF `whaohan/BPT` · [arXiv:2411.07025](https://arxiv.org/abs/2411.07025) | **MIT** *(HF card)* | **`E29` Live Colab Pro `8K` Artist Retopology (`bpt_8k_external` on `CORE3D_REGISTRY`, `1.64 GB`):** Completed `3/4` assets (`Robot 2,422f` `-84.86%` `2.48×` cleaner than E24 `6K`, `Box 708f` watertight, `Umbrella 656f`; honest T4 timeout on hollow `Vespa`). |
| 39 | **TreeMeshGPT** | Stefan Lionar, Jiabin Liang, Gim Hee Lee *(Sea AI Lab, NUS)* | **CVPR 2025** | `sail-sg/TreeMeshGPT` · [arXiv:2503.11629](https://arxiv.org/abs/2503.11629) | **MIT** | **`E24` M4 MPS Feasibility Probe & Honest `F23` Diagnosis (`420.5M` params, `5.05 GB` 7-bit / `5.07 GB` 9-bit GDrive ckpts):** Live MPS microbench (`32.0 tok/s`, `>=171.9–343.8s` lower bound) proved autoregressive quantized triangle regeneration destroys `E16` SAM 2.1 parts & `E17/E19` PBR maps → motivated zero-CUDA Blender Cycles High→Low `2048px` Normal/ORM baking. |
| 40 | **Chord** *(Ubisoft LaForge)* | Zhi Ying, Boxiang Rong, Jingyu Wang, Maoyuan Xu *(Ubisoft LaForge)* | **SIGGRAPH Asia 2025** | HF `Ubisoft/ubisoft-laforge-chord` · [arXiv:2509.09952](https://arxiv.org/abs/2509.09952) | **Ubisoft ML License (Research-Only Copyleft, `gated: auto`)** | **Surveyed SVBRDF Material Estimator (`2.76 GB`):** Chain-of-Rendering Decomposition trained on `MatSynth` extracting Base Color/Normal/Height/Roughness/Metalness; academic reference only due to copyleft research license. |
| 41 | **RGB↔X** | Zheng Zeng, Valentin Deschaintre, Iliyan Georgiev, Yannick Hold-Geoffroy, Yiwei Hu, Fujun Luan, Ling-Qi Yan, Miloš Hašan *(UCSB, Adobe Research)* | **SIGGRAPH 2024** | `zheng95z/rgbx` · HF `zheng95z/rgb-to-x` · [arXiv:2405.00666](https://arxiv.org/abs/2405.00666) | **Adobe Research License** *(Non-Commercial Only)* | **Surveyed Bidirectional Intrinsic Diffusion (`5.16 GB`):** Historical baseline for `RGB → PBR`; superseded in Pocket3D by `Marigold-IID-Appearance` (upstream combined roughness+metallic ckpt missing + Adobe non-commercial restriction). |
| 42 | **Material Anything** | Xin Huang, Tengfei Wang, Ziwei Liu, Qing Wang *(NPU, NTU)* | **arXiv Nov 2024** | `xhuangcv/MaterialAnything` · [arXiv:2411.15138](https://arxiv.org/abs/2411.15138) | Unreleased *(Project page stub only)* | **Watchlist PBR Architecture Reference:** Triple-head PBR diffusion + confidence masks + UV-space material refiner; no public weights released on HF as of audit date. |
| 43 | **Zero123++ (`v1.2`)** | Ruoxi Shi, Hansheng Chen, Zhuoyang Zhang, Minghua Liu, Chao Xu, Xinyue Wei, Linghao Chen, Chong Zeng, Hao Su *(SUDO AI, UCSD)* | **arXiv Oct 2023** | `SUDO-AI-3D/zero123plus` · HF `sudo-ai/zero123plus-v1.2` · [arXiv:2310.15110](https://arxiv.org/abs/2310.15110) | Apache-2.0 | **`E19` Bounded Multi-View Consistency Feasibility (`5.58 GB` on SSD):** Visually solves `F18` thin-pillar conflict (`Tuk-Tuk ΔE 3.63`), but hits `13.71 GiB` unified RAM & `4.0–5.6 min/obj` on M4 16 GB → reserved for `≥24 GB`/Colab. |
| 44 | **Meta MMS (`mms-tts-tha`)** | Vineel Pratap, Andros Tjandra, Bowen Shi, Paden Tomasello, Arun Babu, et al. *(Meta AI)* | **arXiv May 2023 / JMLR 2024** | HF `facebook/mms-tts-tha` · [arXiv:2305.13516](https://arxiv.org/abs/2305.13516) | **CC-BY-NC-4.0** *(Non-Commercial Academic Only)* | **`E21` Offline Neural Thai VITS TTS (`145 MB`, `769.8 ms`, `RTF 0.128`):** Evaluated alongside built-in `macos_say` inside `TTS_REGISTRY` for Thai spoken status feedback. |
| 45 | **MikkTSpace Tangent-Space Normal Mapping** | Morten S. Mikkelsen *(Univ. of Copenhagen)* | **M.Sc. Thesis 2008** | `mmikk/MikkTSpace` · Blender `mesh.calc_tangents()` | **Zlib / Public Reference** | **`E24` Game-Ready High→Low Retopology (`retopology_engine.py`):** Industry-standard tangent-space basis matching glTF 2.0, Blender Cycles, Godot 4, Unity, and Unreal Engine 5 so `2048px` baked normal maps render seam-free on `6K` retopologized meshes. |
| 46 | **Quaternion SLERP** | Ken Shoemake *(Singer-Link)* | **ACM SIGGRAPH 1985** | `DOI: 10.1145/325165.325242` | **Foundational Algorithm** | **`E27` Multi-Clip Locomotion Blending (`animation_blender_pack.py`):** Shortest-arc unit-quaternion spherical linear interpolation (`quat_slerp`) + C¹ smoothstep blending unifying `idle → walk → run → wave → idle` (`180` frames, `0.0000 m` foot ground). |
| 47 | **NVIDIA Nemotron 3.5 (Super VL 120B & Lightning 30B)** | NVIDIA Research & Nemotron Team | **arXiv 2026** | HF `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` · `build.nvidia.com` · [arXiv:2610.38095](https://arxiv.org/abs/2610.38095) | **NVIDIA Open Model / OpenMDW-1.1** | **`E30–E32` Frontier Cloud Eval & Blind-Judge Audit (`src/providers/nvidia_nim.py`):** Hybrid Mamba-Transformer MoE (`120B-A12B` & `30B-A3B`) evaluated head-to-head against local M4 `WePM-4B-WiSE25/45` (`E31`: `4B` beats `30B` overall and `120B` on Task B) and deployed as external `120B` blind rubric auditor (`E30`: `8/8` A/B alignment; logged hosted `image_url` HTTP 503 outage `F26`). |
| 48 | **NVIDIA Nemotron 3 Nano Omni (`30B-A3B`)** | NVIDIA Research & Nemotron Team | **arXiv 2026** | HF `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` · [arXiv:2604.24954](https://arxiv.org/abs/2604.24954) | **NVIDIA Open Model License** | **`E31–E32` Cloud Omni-Modal Speech Probe (`nvidia_omni_30b`, `default=False`):** Verified `0.0%` CER on English WAV (`4,712 ms`) while documenting honest **`F25`** Thai phonetic collapse (`1,536/1,536` reasoning token exhaustion, `content=""`) proving local `OpenThai2.1-MLX` & `PoopeyASR` are strictly required for Thai/Isan. |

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
| **Blender / Cycles AgX (`bpy` 5.2.5 LTS), `trimesh`, `xatlas`, `rembg` (U²-Net)** | Blender Foundation · `mikedh` · `jpcy` · `danielgatis` | `blender.org` · `mikedh/trimesh` · `jpcy/xatlas` · `danielgatis/rembg` | GPL / MIT | Headless Cycles AgX PBR rendering & `E24` High→Low `2048px` Normal/Albedo/ORM baking, Warm Blender CAD compilation, automated manifold/16K Rig-Ready `.fbx/.glb/.obj` prep, `E22`/`E27` zero-CUDA rigging & exploded-view export, UV atlas unwrapping, and foreground matting. |
| **Three.js** | Ricardo Cabello (`mrdoob`) & contributors | `mrdoob/three.js` · `threejs.org` | MIT | Offline vendored WebGL PBR 3D studio viewport & side-by-side comparator on the interactive project page. |
| **OpenThai2.1 ASR Offline** | iApp Technology *(OpenThai)* | HF `iapp/OpenThai2.1-ASR-Offline-20261212` · `openthai.ai` | OpenThai Community License 1.1 *(`<10M USD/yr` + ShareAlike)* | **v10 `E21` Primary Offline Thai/EN/Isan ASR (`3.24 GB`, `whisper-large-v3-turbo` 809M):** #1 Thai offline leaderboard (`13.67` CER; Khon Kaen Isan `2.52%`) running locally on M4 MPS. |
| **Thonburian Whisper (`whisper-th-medium-combined`)** | Biodatlab *(Looloo Tech / Mahidol)* | HF `biodatlab/whisper-th-medium-combined` | Apache-2.0 | **v10 `E21` Apache-2.0 Thai Whisper Baseline (`1.64 GB`):** Fine-tuned `openai/whisper-medium` on Thai Common Voice 13, FLEURS, and Gowajee. |
| **`mlx-whisper` (`whisper-large-v3-turbo`)** | Apple MLX Community / OpenAI | `ml-explore/mlx-examples` · HF `mlx-community/whisper-large-v3-turbo` | MIT | **v10 `E21` Fast Native Apple Silicon MLX ASR Baseline (`1.61 GB`).** |
| **`gait-motion` (`v0.1.0`)** | `@na-bey` *(Physical Therapist)* | `github.com/na-bey/gait-motion` | **MIT** | **`E22` & `E27` Procedural 27-Joint Locomotion Engine (`10 KB`, Python 3.10+ stdlib 0-deps):** Analytic 2D knee IK + pelvis-thorax counter-rotation generating Blender-ready `walk.bvh`/`run.bvh`/`mix.bvh` + `knee_deg`/`lowest_cm` ground-contact QA CSV and inspiring `E27` `animation_blender_pack.py` `showcase_mix` multi-engine packaging. |
| **Kenney Furniture Kit & Quaternius CC0 Packs** | Kenney (`kenney.nl`) · Quaternius (`quaternius.com`) | `kenney.nl/assets/furniture-kit` · `quaternius.com/packs/ultimatehomeinterior.html`, `ultimatefurniture.html`, `universalbasecharacters.html` | **CC0 1.0 Universal (Public Domain)** | **v10 `E20`/`E22`/`E25` Verified CC0 Low-Poly glTF/FBX Asset Packs:** Commercial-safe interior furniture (140+ Kenney assets, Quaternius interior/furniture) & rigged base humanoid test meshes. |
| **HD-2D World Builder, Open 3D Skills, Material Painter & ThreeRT** | `Return7-T` · `Moh4696` · `alla2001` · MeshyAI | `Return7-T/hd2d-world-builder` (MIT) · `Moh4696/open-3d-skills` (MIT) · `alla2001/material-painter` (GPL-3.0) · `meshy-dev/ThreeRT` (MIT SDK) | MIT / GPL-3.0 | **Tech Radar & `E27` Engineering References:** `Moh4696/open-3d-skills` (MIT) directly inspired `E27` `src/mesh_3d/exploded_view_reel.py` technical exploded-view assembly reels; walkable clearance QA (`check-clearance.py`), native Rust+wgpu Metal PBR painting, and future `9.9 MB` native WebGPU app packaging. |
| **`img2threejs`, `cpp-3d-styles` & `Lemo-Opuscar`** | `hoainho` · `petergpt` · Lemomo/LemoLab | `hoainho/img2threejs` (Apache-2.0) · `petergpt/cpp-3d-styles` (MIT) · `lemomo-ai/lemo-opuscar` (Code MIT / Docs `CC BY-NC 4.0`) | Apache-2.0 / MIT / Split `CC BY-NC 4.0` | **Tech Radar Procedural 3D & Demo Video References:** Pure TypeScript `THREE.Group` + Python stdlib QA gate (`img2threejs`) and deterministic 1080p code-to-video presentation reels (`cpp-3d-styles` MIT / `Lemo-Opuscar` academic coursework). |
| **NVIDIA NIM Build API** | NVIDIA Corporation | `build.nvidia.com` (`integrate.api.nvidia.com/v1`) | NVIDIA API Terms *(Developer Preview)* | **`E30–E32` Opt-In Cloud Inference Gateway (`src/providers/nvidia_nim.py`):** OpenAI-compatible HTTPS API powering optional `120B` Live Studio critique (`/api/vlm-critique`), `30B/120B` `E11-Bench-50` benchmarks, and `Omni-30B` probes (`0.00` Colab Units, strictly offline-safe). |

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

@inproceedings{xiang2025trellis,
  title     = {Structured 3D Latents for Scalable and Versatile 3D Generation},
  author    = {Xiang, Jianfeng and Lv, Zelong and Xu, Sicheng and Deng, Yu and Wang, Ruicheng and Zhang, Bowen and Chen, Dong and Tong, Xin and Yang, Jiaolong},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  note      = {arXiv:2412.01506; TRELLIS-image-large 1.2B (MIT License), evaluated in Pocket3D E28}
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

@article{ye2024stablenormal,
  title   = {StableNormal: Reducing Diffusion Variance for Stable and Sharp Normal},
  author  = {Ye, Chongjie and Qiu, Lingteng and Gu, Xiaodong and Zuo, Qi and Wu, Yushuang and Dong, Zilong and Bo, Liefeng and Xiu, Yuliang},
  journal = {ACM Transactions on Graphics (TOG)},
  year    = {2024},
  note    = {arXiv:2406.16864; basis for StableDelight (Stable-X/StableDelight)}
}

@article{ke2025marigold,
  title   = {Marigold: Affordable Adaptation of Diffusion-Based Image Generators for Image Analysis},
  author  = {Ke, Bingxin and Qu, Kevin and Wang, Tianfu and Metzger, Nando and Huang, Shengyu and Li, Bo and Obukhov, Anton and Schindler, Konrad},
  journal = {arXiv preprint arXiv:2505.09358},
  year    = {2025}
}

@inproceedings{huang2025mvadapter,
  title     = {MV-Adapter: Multi-view Consistent Image Generation Made Easy},
  author    = {Huang, Zehuan and Guo, Yuan-Chen and Wang, Haoran and Yi, Ran and Ma, Lizhuang and Cao, Yan-Pei and Sheng, Lu},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025},
  note      = {arXiv:2412.03632}
}

@article{hunyuan3d21_2025,
  title   = {Hunyuan3D 2.1: From Images to High-Fidelity 3D Assets with Production-Ready PBR Material},
  author  = {{Team Hunyuan3D} and Yang, Shuhui and Yang, Mingxin and Feng, Yifei and Huang, Xin and Zhang, Sheng and He, Zebin and Luo, Di and Liu, Haolin and Zhao, Yunfei and Lin, Qingxiang and Lai, Zeqiang and others},
  journal = {arXiv preprint arXiv:2506.15442},
  year    = {2025}
}

@inproceedings{lin2025partcrafter,
  title     = {PartCrafter: Structured 3D Mesh Generation via Compositional Latent Diffusion Transformers},
  author    = {Lin, Yuchen and Lin, Chenguo and Pan, Panwang and Yan, Honglei and Feng, Yiqiang and Mu, Yadong and Fragkiadaki, Katerina},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  note      = {arXiv:2506.05573}
}

@inproceedings{yang2025omnipart,
  title     = {OmniPart: Part-Aware 3D Generation with Semantic Decoupling and Structural Cohesion},
  author    = {Yang, Yunhan and Zhou, Yufan and Guo, Yuan-Chen and Zou, Zi-Xin and Huang, Yukun and Liu, Ying-Tian and Xu, Hao and Liang, Ding and Cao, Yan-Pei and Liu, Xihui},
  booktitle = {SIGGRAPH Asia Conference Papers},
  year      = {2025},
  note      = {arXiv:2507.06165}
}

@inproceedings{liu2025partfield,
  title     = {PartField: Learning 3D Feature Fields for Part Segmentation and Beyond},
  author    = {Liu, Minghua and Uy, Mikaela Angelina and Xiang, Donglai and Su, Hao and Fidler, Sanja and Sharp, Nicholas and Gao, Jun},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025},
  note      = {arXiv:2504.11451}
}

@inproceedings{wang2025orientanything,
  title     = {Orient Anything: Learning Robust Object Orientation Estimation from Rendering 3D Models},
  author    = {Wang, Zehan and Zhang, Ziang and Pang, Tianyu and Du, Chao and Zhao, Hengshuang and Zhao, Zhou},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  year      = {2025},
  note      = {arXiv:2412.18605}
}

@inproceedings{sun2025layoutvlm,
  title     = {LayoutVLM: Differentiable Optimization of 3D Layout via Vision-Language Models},
  author    = {Sun, Fan-Yun and Liu, Weiyu and Gu, Siyi and Lim, Dylan and Bhat, Goutam and Tombari, Federico and Li, Manling and Haber, Nick and Wu, Jiajun},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  note      = {arXiv:2412.02193}
}

@inproceedings{yang2024holodeck,
  title     = {Holodeck: Language Guided Generation of 3D Embodied AI Environments},
  author    = {Yang, Yue and Sun, Fan-Yun and Weihs, Luca and VanderBilt, Eli and Herrasti, Alvaro and Han, Winson and Wu, Jiajun and Haber, Nick and Krishna, Ranjay and Liu, Lingjie and Callison-Burch, Chris and Yatskar, Mark and Kembhavi, Aniruddha and Clark, Christopher},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024},
  note      = {arXiv:2312.09067}
}

@inproceedings{huang2025midi,
  title     = {MIDI: Multi-Instance Diffusion for Single Image to 3D Scene Generation},
  author    = {Huang, Zehuan and Guo, Yuan-Chen and An, Xingqiao and Yang, Yunhan and Li, Yangguang and Zou, Zi-Xin and Liang, Ding and Liu, Xihui and Cao, Yan-Pei and Sheng, Lu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  note      = {arXiv:2412.03558}
}

@article{nathong2026poopeyasr,
  title   = {Paxa PoopeyASR: A Syllable-Rate Speech Recognizer for Thai and English},
  author  = {Nathong, Pakorn and Jirabovonvisut, Phatrasek and Chaksangchaichot, Chompakorn},
  journal = {arXiv preprint arXiv:2612.05198},
  year    = {2026}
}

@misc{iapp2026openthai21asr,
  title        = {OpenThai2.1-ASR-Offline-20261212: Offline Thai-English Automatic Speech Recognition},
  author       = {{iApp Technology}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212}}
}

@misc{biodatlab2024thonburian,
  title        = {Thonburian Whisper: Fine-tuned Whisper Medium for Thai ASR (whisper-th-medium-combined)},
  author       = {{Biodatlab}},
  year         = {2024},
  howpublished = {\url{https://huggingface.co/biodatlab/whisper-th-medium-combined}}
}

@article{chen2024f5tts,
  title   = {F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching},
  author  = {Chen, Yushen and Niu, Zhikang and Ma, Ziyang and Deng, Keqi and Wang, Chunhui and Zhao, Jian and Yu, Kai and Chen, Xie},
  journal = {arXiv preprint arXiv:2410.06885},
  year    = {2024}
}

@article{zhang2025unirig,
  title   = {One Model to Rig Them All: Diverse Skeleton Rigging with UniRig},
  author  = {Zhang, Jia-Peng and Pu, Cheng-Feng and Guo, Meng-Hao and Cao, Yan-Pei and Hu, Shi-Min},
  journal = {ACM Transactions on Graphics (TOG) — Proceedings of SIGGRAPH},
  year    = {2025},
  doi     = {10.1145/3730930},
  note    = {arXiv:2504.12451}
}

@article{liu2025riganything,
  title   = {RigAnything: Template-Free Autoregressive Rigging for Diverse 3D Assets},
  author  = {Liu, Isabella and Xu, Zhan and Yifan, Wang and Tan, Hao and Xu, Zexiang and Wang, Xiaolong and Su, Hao and Shi, Zifan},
  journal = {ACM Transactions on Graphics (TOG) — Proceedings of SIGGRAPH},
  year    = {2025},
  note    = {arXiv:2502.09615}
}

@inproceedings{song2025magicarticulate,
  title     = {MagicArticulate: Make Your 3D Models Articulation-Ready},
  author    = {Song, Chaoyue and Zhang, Jianfeng and Li, Xiu and Yang, Fan and Chen, Yiwen and Xu, Zhongcong and Liew, Jun Hao and Guo, Xiaoyang and Liu, Fayao and Feng, Jiashi and Lin, Guosheng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  note      = {arXiv:2502.12135}
}

@inproceedings{song2025puppeteer,
  title     = {Puppeteer: Rig and Animate Your 3D Models},
  author    = {Song, Chaoyue and Li, Xiu and Yang, Fan and Xu, Zhongcong and Wei, Jiacheng and Liu, Fayao and Feng, Jiashi and Lin, Guosheng and Zhang, Jianfeng},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  note      = {Spotlight, arXiv:2508.10898}
}

@inproceedings{guo2025makeitanimatable,
  title     = {Make-It-Animatable: An Efficient Framework for Authoring Animation-Ready 3D Characters},
  author    = {Guo, Zhiyang and Xiang, Jinxu and Ma, Kai and Zhou, Wengang and Li, Houqiang and Zhang, Ran},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  note      = {Highlight, arXiv:2411.18197}
}

@misc{nabey2026gaitmotion,
  title        = {gait-motion: Procedural 27-Joint Biomechanical Walk/Run BVH Generator for Blender},
  author       = {{na-bey}},
  year         = {2026},
  howpublished = {\url{https://github.com/na-bey/gait-motion}},
  note         = {v0.1.0, MIT License}
}

@article{kwak2026solv3r,
  title   = {Solv3R: 3D Looped Transformer as a Multi-view Solver},
  author  = {Kwak, Jeong-gi and Tagliasacchi, Andrea and Kagami, Sho and Ono, Yuki and Yi, Kwang Moo},
  journal = {arXiv preprint arXiv:2611.02857},
  year    = {2026}
}

@inproceedings{yang2025gateddeltanet,
  title     = {Gated Delta Networks: Improving Mamba2 with Delta Rule},
  author    = {Yang, Songlin and Kautz, Jan and Hatamizadeh, Ali},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  note      = {arXiv:2412.06464}
}

@misc{qwen2026qwen4,
  title        = {Qwen4-35B-A3B: Native Multimodal MoE with Hybrid Gated DeltaNet and Qwen Sparse Attention},
  author       = {{Qwen Team}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Qwen/Qwen4-35B-A3B}},
  note         = {Apache-2.0 License, released 4 Dec 2026}
}

@article{li2025triposg,
  title   = {TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models},
  author  = {Li, Yangguang and Zou, Zi-Xin and Liu, Zexiang and Wang, Dehu and Liang, Yuan and Yu, Zhipeng and Liu, Xingchao and Guo, Yuan-Chen and Liang, Ding and Ouyang, Wanli and Cao, Yan-Pei},
  journal = {arXiv preprint arXiv:2502.06608},
  year    = {2025}
}

@article{ye2025hi3dgen,
  title   = {Hi3DGen: High-fidelity 3D Geometry Generation from Images via Normal Bridging},
  author  = {Ye, Chongjie and Wu, Yushuang and Lu, Ziteng and Chang, Jiahao and Guo, Xiaoyang and Zhou, Jiaqing and Zhao, Hao and Han, Xiaoguang},
  journal = {arXiv preprint arXiv:2503.22236},
  year    = {2025}
}

@inproceedings{wu2025direct3ds2,
  title     = {Direct3D-S2: Gigascale 3D Generation Made Easy with Spatial Sparse Attention},
  author    = {Wu, Shuang and Lin, Youtian and Zhang, Feihu and Zeng, Yifei and Yang, Yikang and Bao, Yajie and Qian, Jiachen and Zhu, Siyu and Cao, Xun and Torr, Philip and Yao, Yao},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  note      = {arXiv:2505.17412}
}

@article{li2025step1x3d,
  title   = {Step1X-3D: Towards High-Fidelity and Controllable Generation of Textured 3D Assets},
  author  = {Li, Weiyu and Zhang, Xuanyang and Sun, Zheng and Qi, Di and Li, Hao and Cheng, Wei and Cai, Weiwei and Wu, Shihao and Liu, Jiarui and Wang, Zihao and others},
  journal = {arXiv preprint arXiv:2505.07747},
  year    = {2025}
}

@article{chen2024meshanythingv2,
  title   = {MeshAnything V2: Artist-Created Mesh Generation With Adjacent Mesh Tokenization},
  author  = {Chen, Yiwen and Wang, Yikai and Luo, Yihao and Wang, Zhengyi and Chen, Zilong and Zhu, Jun and Zhang, Chi and Lin, Guosheng},
  journal = {arXiv preprint arXiv:2408.02555},
  year    = {2024}
}

@article{weng2024bpt,
  title   = {Scaling Mesh Generation via Compressive Tokenization},
  author  = {Weng, Haohan and Zhao, Zibo and Lei, Biwen and Yang, Xianghui and Liu, Jian and Lai, Zeqiang and Chen, Zhuo and Liu, Yuhong and Jiang, Jie and Guo, Chunchao and Zhang, Tong and Gao, Shenghua and Chen, C. L. Philip},
  journal = {arXiv preprint arXiv:2411.07025},
  year    = {2024}
}

@inproceedings{lionar2025treemeshgpt,
  title     = {TreeMeshGPT: Artistic Mesh Generation with Autoregressive Tree Sequencing},
  author    = {Lionar, Stefan and Liang, Jiabin and Lee, Gim Hee},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  note      = {arXiv:2503.11629}
}

@inproceedings{ying2025chord,
  title     = {Chord: Chain of Rendering Decomposition for PBR Material Estimation from Generated Texture Images},
  author    = {Ying, Zhi and Rong, Boxiang and Wang, Jingyu and Xu, Maoyuan},
  booktitle = {SIGGRAPH Asia Conference Papers},
  year      = {2025},
  note      = {arXiv:2509.09952}
}

@inproceedings{zeng2024rgbx,
  title     = {RGB$\leftrightarrow$X: Image Decomposition and Synthesis Using Material- and Lighting-Aware Diffusion Models},
  author    = {Zeng, Zheng and Deschaintre, Valentin and Georgiev, Iliyan and Hold-Geoffroy, Yannick and Hu, Yiwei and Luan, Fujun and Yan, Ling-Qi and Ha{\v{s}}an, Milo{\v{s}}},
  booktitle = {ACM SIGGRAPH Conference Papers},
  year      = {2024},
  note      = {arXiv:2405.00666}
}

@article{huang2024materialanything,
  title   = {Material Anything: Generating Materials for Any 3D Object via Diffusion},
  author  = {Huang, Xin and Wang, Tengfei and Liu, Ziwei and Wang, Qing},
  journal = {arXiv preprint arXiv:2411.15138},
  year    = {2024}
}

@article{shi2023zero123plus,
  title   = {Zero123++: a Single Image to Consistent Multi-view Diffusion Base Model},
  author  = {Shi, Ruoxi and Chen, Hansheng and Zhang, Zhuoyang and Liu, Minghua and Xu, Chao and Wei, Xinyue and Chen, Linghao and Zeng, Chong and Su, Hao},
  journal = {arXiv preprint arXiv:2310.15110},
  year    = {2023}
}

@article{pratap2023mms,
  title   = {Scaling Speech Technology to 1,000+ Languages},
  author  = {Pratap, Vineel and Tjandra, Andros and Shi, Bowen and Tomasello, Paden and Babu, Arun and Kundu, Sayani and Elkahky, Ali and Ni, Zhaoheng and Vyas, Apoorv and Fazel-Zarandi, Maryam and Baevski, Alexei and Adi, Yossi and Zhang, Xiaohui and Hsu, Wei-Ning and Conneau, Alexis and Auli, Michael},
  journal = {arXiv preprint arXiv:2305.13516},
  year    = {2023}
}

@misc{moh4696_open3dskills,
  title        = {open-3d-skills: Agentic 3D Viewport, Exploded-View Assembly Reels, and Headless Frame Capture Skills},
  author       = {{Moh4696}},
  year         = {2026},
  howpublished = {\url{https://github.com/Moh4696/open-3d-skills}},
  note         = {MIT License; inspired Pocket3D E27 exploded\_view\_reel.py}
}

@mastersthesis{mikkelsen2008mikktspace,
  title  = {Simulation of Wrinkled Surfaces Revisited},
  author = {Mikkelsen, Morten S.},
  school = {Department of Computer Science, University of Copenhagen},
  year   = {2008},
  note   = {Origin of MikkTSpace tangent-space normal-map standard used in Blender Cycles baking and glTF 2.0 (Pocket3D E24)}
}

@misc{blender2025cycles,
  title        = {Blender 5.2 LTS and Cycles Physically-Based Renderer with AgX Color Management},
  author       = {{Blender Online Community}},
  year         = {2025},
  howpublished = {\url{https://www.blender.org/}},
  note         = {GNU GPL-3.0; used for headless bpy 5.2.5 Cycles AgX rendering, High-to-Low normal/ORM baking (E24), and zero-CUDA rigging (E22, E27)}
}

@inproceedings{shoemake1985slerp,
  title     = {Animating Rotation with Quaternion Curves},
  author    = {Shoemake, Ken},
  booktitle = {Proceedings of the 12th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH)},
  pages     = {245--254},
  year      = {1985},
  doi       = {10.1145/325165.325242}
}

@article{nvidia2026nemotron35,
  title   = {Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI},
  author  = {{NVIDIA}},
  journal = {arXiv preprint arXiv:2610.38095},
  year    = {2026},
  note    = {NVIDIA Open Model / OpenMDW-1.1 License; 120B-A12B Super VL and 30B-A3B Lightning evaluated in Pocket3D E30--E32}
}

@article{nvidia2026nemotron3omni,
  title   = {Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence},
  author  = {{NVIDIA}},
  journal = {arXiv preprint arXiv:2604.24954},
  year    = {2026},
  note    = {NVIDIA Open Model License; 30B-A3B omni-modal audio/vision/text model probed in Pocket3D E31--E32 (F25)}
}

@misc{nvidia2026nim,
  title        = {NVIDIA NIM Microservices and Build API Catalog},
  author       = {{NVIDIA Corporation}},
  year         = {2026},
  howpublished = {\url{https://build.nvidia.com/}},
  note         = {OpenAI-compatible inference API (\texttt{integrate.api.nvidia.com/v1}) integrated as opt-in provider in Pocket3D v12 E30--E32 (\texttt{src/providers/nvidia\_nim.py})}
}

@article{ke2025marigoldnormals,
  title   = {Marigold: Affordable Adaptation of Diffusion-Based Image Generators for Image Analysis (Surface Normals v1.1)},
  author  = {Ke, Bingxin and Qu, Kevin and Wang, Tianfu and Metzger, Nando and Huang, Shengyu and Li, Bo and Obukhov, Anton and Schindler, Konrad},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI) / CVPR 2024},
  year    = {2025},
  note    = {Apache-2.0 License; \texttt{prs-eth/marigold-normals-v1-1} FP16 multi-view normal extraction in Pocket3D v13.0 E33}
}

@misc{barrebrisebois2012rnm,
  title        = {Blending in Detail: Reoriented Normal Mapping (RNM)},
  author       = {Barr{\'e}-Brisebois, Colin and Hill, Stephen},
  year         = {2012},
  howpublished = {\url{https://blog.selfshadow.com/publications/blending-in-detail/}},
  note         = {OpenGL tangent-space normal detail fusion implemented in Pocket3D v13.0 E33 (\texttt{src/mesh\_3d/pbr\_v2\_bake\_engine.py})}
}
```
