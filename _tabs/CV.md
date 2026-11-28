---
layout: page
title: CV
icon: fas fa-file-lines
order: 1
---

# Damien Aupretre

Engineering student at **CentraleSupélec**, working in computer vision (image restoration, computational photography, generative modeling). I build methods from the ground up, both to publish and to understand what makes them work.

[damien.aupretre@student-cs.fr](mailto:damien.aupretre@student-cs.fr) · +33 7 67 91 90 60 · +82 10 64 69 27 63 · [GitHub](https://github.com/TheTrigun99) · [LinkedIn](https://www.linkedin.com/in/damien-aupretre)

<a class="cv-download" href="{{ '/assets/cv/Damien_Aupretre_Resume.pdf' | relative_url }}" download>
  <i class="fas fa-download"></i> Download CV (PDF)
</a>

---

## Publications

**LiDeR: Linear-Light Synthesis and Detail-Preserving Diffusion for Reflection Removal** *(Nov 2026)*  
S. Lee\*, **D. Aupretre**\*, T. H. Kim. *Under review.* (\*Equal contribution)

---

## Research Experience

### Research Intern — VILAB, Hanyang University *(Aug 2026 – present)*
*Seoul, South Korea · Advisor: Prof. Tae Hyun Kim*  
Co-first author on **LiDeR**, a single-step pixel-space diffusion framework for single-image reflection removal.

- **Physics-based RAW-to-sRGB simulator:** Architected and optimized a linear-light data synthesis pipeline (Python, LibRaw, CIE XYZ, Adobe DNG SDK / ACR3 tone curve) modeling Fresnel reflectance, thin-lens defocus, double-glazing ghosting, and a randomized ISP pipeline to generate **245k training pairs** from 8.5k RAW photos and 2k HDR panoramas.
- **Controlled scientific ablations:** Isolated linear-light vs. sRGB mixing at matched reflection strength, proving **+1.8 to +3.4 dB PSNR** gains across real benchmarks; showed that retraining published architectures (RDNet, PRISM, DSIT) on our data improves all models by up to **+2.09 dB**.
- **Model design & restoration analysis:** Co-designed and conducted frequency-domain and detail-preservation analyses for our 0.8B pixel-space diffusion transformer + lightweight detail refiner (PDR), achieving the best average PSNR/SSIM across Real20, Nature20, and SIR2 (29.17 dB / 0.936) and **+1.53 dB PSNR** on OpenRR-1k (**37.5 ms** inference on RTX 4090, **18.7× faster** than 20B WindowSeat).

---

## Education

- **CentraleSupélec, Université Paris-Saclay** — *M.Eng. (Diplôme d'Ingénieur)* *(2024 – 2027)*  
  Coursework in machine learning, deep learning, statistics, optimization, and health data science.  
  **Current GPA: 3.77/4.0**
- **Hanyang University** — *Exchange Student* *(Mar – Jul 2026)*  
  **GPA: 4.10/4.50**
- **Lycée Kléber** — *CPGE PC\** *(2022 – 2024)*  
  Two-year intensive preparation for the French *grandes écoles* entrance examinations.  
  Admitted to **École Polytechnique** (ranked 1st in France), CentraleSupélec, and Mines Paris – PSL.
- **Deutsch-Französisches Gymnasium (DFG/LFA)** — *Bilingual French–German Abitur* *(2015 – 2022)*  
  Final grade: 1.0 / 1.0 (highest attainable). Majors: mathematics, biology, chemistry.

---

## Selected Projects

### [Diffusion Models from Scratch — DDPM, DDIM, Classifier-Free Guidance]({{ '/posts/DDPM/' | relative_url }}) *(2026)*
- Implemented denoising diffusion in PyTorch with a U-Net denoiser trained on MNIST ([code](https://github.com/TheTrigun99/ProjectsDL)).
- Studied the model by ablation rather than scaling: trained the denoiser with time conditioning removed and compared the simple loss against ELBO weighting.
- Implemented DDIM's deterministic sampler, reaching comparable fidelity in a fifth of the sampling steps, and added classifier-free guidance for class-conditional generation.

### [Gap-Safe Screening for the LASSO — Solver for the p ≫ n Regime]({{ '/posts/SOTA_lasso/' | relative_url }}) *(2026)*
- Built the duality-gap safe region of Fercoq, Gramfort & Salmon (ICML 2015) into a coordinate-descent solver, deriving the dual problem and using the duality gap as the stopping criterion ([code](https://github.com/TheTrigun99/mlfromscratch/tree/main/lasso)).
- On the Leukemia dataset, cut solver runtime from over 10 minutes to 80 seconds in pure NumPy, matching scikit-learn's regularization path.

### Multimodal Genomic Biomarkers for Pediatric Brain Tumors — CentraleSupélec *(2025)*
- Compared sparse classification methods (LASSO logistic regression, Sparse Discriminant Analysis, SGCCA) on joint gene-expression and DNA-alteration data.
- Narrowed 15,000+ genomic variables down to a small set of interpretable biomarkers per tumor class.

### [Word2Vec Skip-Gram with Negative Sampling, from Scratch]({{ '/posts/word2vec/' | relative_url }}) *(2025)*
- Implemented the full NumPy training pipeline, replacing the intractable full-vocabulary softmax with negative sampling and subsampling ([code](https://github.com/TheTrigun99/Word2vecfscratch)).

### TIPE — Independent Experimental Physics Project, Lycée Kléber *(2023)*
- Modeled the ejection of a ping-pong ball from a water-filled cup from capillarity and buoyancy principles.

### [Diffusion Models from Scratch — DDPM, DDIM, Classifier-Free Guidance]({{ '/posts/DDPM/' | relative_url }}) *(2026)*
- Implemented denoising diffusion in PyTorch with a U-Net denoiser trained on MNIST ([code](https://github.com/TheTrigun99/ProjectsDL)).
- Studied the model by ablation rather than scaling: trained the denoiser with time conditioning removed and compared the simple loss against ELBO weighting.
- Implemented DDIM's deterministic sampler, reaching comparable fidelity in a fifth of the sampling steps, and added classifier-free guidance for class-conditional generation.

### [Gap-Safe Screening for the LASSO — Solver for the $p \gg n$ Regime]({{ '/posts/SOTA_lasso/' | relative_url }}) *(2026)*
- Built the duality-gap safe region of Fercoq, Gramfort & Salmon (ICML 2015) into a coordinate-descent solver, deriving the dual problem and using the duality gap as the stopping criterion ([code](https://github.com/TheTrigun99/mlfromscratch/tree/main/lasso)).
- On the Leukemia dataset, cut solver runtime from over 10 minutes to 80 seconds in pure NumPy, matching scikit-learn's regularization path.

### Multimodal Genomic Biomarkers for Pediatric Brain Tumors — CentraleSupélec *(2025)*
- Compared sparse classification methods (LASSO logistic regression, Sparse Discriminant Analysis, SGCCA) on joint gene-expression and DNA-alteration data.
- Narrowed 15,000+ genomic variables down to a small set of interpretable biomarkers per tumor class.

### [Word2Vec Skip-Gram with Negative Sampling, from Scratch]({{ '/posts/word2vec/' | relative_url }}) *(2025)*
- Implemented the full NumPy training pipeline, replacing the intractable full-vocabulary softmax with negative sampling and subsampling ([code](https://github.com/TheTrigun99/Word2vecfscratch)).

### TIPE — Independent Experimental Physics Project, Lycée Kléber *(2023)*
- Modeled the ejection of a ping-pong ball from a water-filled cup from capillarity and buoyancy principles.

---

## Technical Writing

**[thetrigun99.github.io](https://thetrigun99.github.io)** — Notes on machine learning and generative modeling, in French and English. Each post pairs mathematical derivations with a from-scratch implementation ([ProjectsDL](https://github.com/TheTrigun99/ProjectsDL), [mlfromscratch](https://github.com/TheTrigun99/mlfromscratch)): [Ridge]({{ '/posts/ridge/' | relative_url }}) and [LASSO]({{ '/posts/lasso/' | relative_url }}) regression, [gap-safe screening]({{ '/posts/SOTA_lasso/' | relative_url }}), [Word2Vec]({{ '/posts/word2vec/' | relative_url }}), and [DDPM/DDIM]({{ '/posts/DDPM/' | relative_url }}).

---

## Skills

- **Programming:** Python (PyTorch, NumPy, pandas, scikit-learn), R, LaTeX, Git
- **Methods:** Computer vision, image restoration, computational photography, deep learning, generative modeling (diffusion, flow matching), convex optimization, sparse and high-dimensional statistics
- **Languages:** French (native), German (fluent, C1 certified), English (fluent)
