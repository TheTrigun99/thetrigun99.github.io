---
layout: page
title: CV
icon: fas fa-file-lines
order: 1
---

# Damien Aupretre

Master's student (M.Eng.) at **CentraleSupélec**, working in computer vision (image restoration, generative modeling).

[damien.aupretre@student-cs.fr](mailto:damien.aupretre@student-cs.fr) · +33 7 67 91 90 60 · +82 10 64 69 27 63 · [GitHub](https://github.com/TheTrigun99) · [LinkedIn](https://www.linkedin.com/in/damien-aupretre)

<a class="cv-download" href="{{ '/assets/cv/Damien_Aupretre_Resume.pdf' | relative_url }}" download>
  <i class="fas fa-download"></i> Download CV (PDF)
</a>

---

## Publications

**Physics-Based Data Synthesis and Diffusion for Image Restoration** *(under review)*  
Co-first author; sole developer of the data-synthesis pipeline. Title and venue omitted to preserve double-blind review.

---

## Research Experience

### Research Intern — VILAB, Hanyang University *(Aug 2026 – present)*
*Seoul, South Korea · Advisor: Prof. Tae Hyun Kim*

- **Idea:** Conceived and led the paper's data contribution: identified ISP nonlinearity as an underexplored bottleneck in synthetic sRGB restoration data and proposed transferring linear-light RAW synthesis to the sRGB domain.
- **Simulator:** Built the physics-based RAW-to-sRGB simulator from scratch (Python, LibRaw, CIE XYZ, Adobe DNG SDK): optical degradations and a randomized ISP, generating training pairs from RAW photos and HDR panoramas.
- **Ablations:** Isolated linear-light vs. sRGB data synthesis under matched degradation strength: consistent PSNR gains across real-world benchmarks, including when retraining published restoration architectures on our synthetic data.
- **Model analysis:** Diagnosed restoration failure modes in a pixel-space diffusion transformer and prototyped a corrective module that directly informed the final refinement architecture.

---

## Education

- **CentraleSupélec, Université Paris-Saclay** — *M.Eng. (Diplôme d'Ingénieur)* *(2024 – 2028)*  
  Coursework in machine learning, deep learning, statistics, optimization, and health data science.  
  Current GPA: 3.69/4.0
- **Hanyang University** — *Exchange Student* *(Mar – Jul 2026)*  
  GPA: 4.10/4.50
- **Lycée Kléber** — *CPGE PC\** *(2022 – 2024)*  
  Two-year intensive preparation for the French *grandes écoles* entrance examinations.  
  Admitted to **École Polytechnique** (ranked 1st in France), CentraleSupélec, and Mines Paris – PSL.
- **Deutsch-Französisches Gymnasium (DFG/LFA)** — *Bilingual French–German Abitur* *(2015 – 2022)*  
  Final grade: 1.0 / 1.0 (highest attainable). Majors: mathematics, biology, chemistry.

---

## Selected Projects

### [Diffusion Models from Scratch — DDPM, DDIM, Classifier-Free Guidance]({{ '/posts/DDPM/' | relative_url }}) *(2026)*
- Implemented DDPM in PyTorch (U-Net on MNIST); ablated time conditioning and the simple loss vs. ELBO weighting ([code](https://github.com/TheTrigun99/ProjectsDL)).
- Added DDIM's deterministic sampler (comparable fidelity in 5× fewer sampling steps) and classifier-free guidance.

### [Gap-Safe Screening for the LASSO — Solver for the p ≫ n Regime]({{ '/posts/SOTA_lasso/' | relative_url }}) *(2026)*
- Built the duality-gap safe region of Fercoq, Gramfort & Salmon (ICML 2015) into a coordinate-descent solver, deriving the dual problem and using the duality gap as the stopping criterion ([code](https://github.com/TheTrigun99/mlfromscratch/tree/main/lasso)).
- On the Leukemia dataset, cut solver runtime from 10 min to 80 s (~7.5× speedup) in pure NumPy, matching scikit-learn's regularization path.

### Multimodal Genomic Biomarkers for Pediatric Brain Tumors — CentraleSupélec *(2025)*
- Compared sparse classification methods (LASSO logistic regression, Sparse Discriminant Analysis, SGCCA) on joint gene-expression and DNA-alteration data.
- Narrowed 15,000 genomic variables down to a small set of interpretable biomarkers per tumor class.

---

## Technical Writing

**[thetrigun99.github.io](https://thetrigun99.github.io)** — Notes on machine learning and generative modeling, in French and English. Each post pairs mathematical derivations with a from-scratch implementation ([ProjectsDL](https://github.com/TheTrigun99/ProjectsDL), [mlfromscratch](https://github.com/TheTrigun99/mlfromscratch)): [Ridge]({{ '/posts/ridge/' | relative_url }}) and [LASSO]({{ '/posts/lasso/' | relative_url }}) regression, [gap-safe screening]({{ '/posts/SOTA_lasso/' | relative_url }}), [Word2Vec]({{ '/posts/word2vec/' | relative_url }}), and [DDPM/DDIM]({{ '/posts/DDPM/' | relative_url }}).

---

## Skills

- **Programming:** Python (PyTorch, NumPy, pandas, scikit-learn), LibRaw, Adobe DNG SDK, R, LaTeX, Git
- **Methods:** Computer vision, image restoration, computational photography, deep learning, generative modeling (diffusion, flow matching), convex optimization, sparse and high-dimensional statistics
- **Languages:** French (native), German (fluent, C1 certified), English (fluent)
