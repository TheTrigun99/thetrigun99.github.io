// Damien Aupretre — research resume (public, anonymized version)
// No paper title, venue, task name or numbers in Publications / Research
// experience while the submission is under double-blind review.
// Build: typst compile resume.typ Damien_Aupretre_Resume.pdf

#set page(
  paper: "a4",
  margin: (x: 1.7cm, top: 1.6cm, bottom: 1.5cm),
)
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "en", hyphenate: false)
#set par(justify: true, leading: 0.58em, spacing: 0.62em)
#show link: set text(fill: rgb("#1a3a6b"))

#let rule = line(length: 100%, stroke: 0.5pt + rgb("#444"))

#let section(name) = {
  v(1.15em, weak: true)
  block(breakable: false)[
    #text(size: 10pt, weight: "bold", tracking: 0.12em)[#upper(name)]
    #v(-0.48em)
    #rule
  ]
  v(0.42em, weak: true)
}

// Title flush left, dates flush right, optional italic sub-line beneath.
// The sub-line is a second grid row so it can never collide with the title.
#let entry(title, date, detail: none) = {
  v(0.72em, weak: true)
  block(breakable: false)[
    #grid(
      columns: (1fr, auto),
      align: (left + bottom, right + bottom),
      column-gutter: 0.8em,
      row-gutter: 0.3em,
      text(size: 11pt)[#title],
      text(size: 10pt, style: "italic", fill: rgb("#333"))[#date],
      ..if detail != none {
        (text(size: 9.8pt, style: "italic", fill: rgb("#333"))[#detail], [])
      } else { () },
    )
  ]
  v(0.3em, weak: true)
}

// Indented lines, no bullet markers.
#let items(..lines) = {
  pad(left: 0.5em, {
    set par(leading: 0.54em, spacing: 0.36em, justify: true)
    set text(size: 10.1pt)
    lines.pos().join(parbreak())
  })
}

// ─────────────────────────────── header ───────────────────────────────

#align(center)[
  #text(size: 20pt, tracking: 0.04em)[Damien Aupretre]

  #v(-0.3em)
  #text(size: 10pt)[
    #link("mailto:damien.aupretre@student-cs.fr")[damien.aupretre\@student-cs.fr]
    #h(0.5em) · #h(0.5em) +33 7 67 91 90 60
    #h(0.5em) · #h(0.5em) #link("https://thetrigun99.github.io")[thetrigun99.github.io]
    #h(0.5em) · #h(0.5em) #link("https://github.com/TheTrigun99")[github.com/TheTrigun99]
  ]
]

#v(0.6em)

#text(size: 10.2pt)[
  Master's student (M.Eng.) at CentraleSupélec, working in computer vision (image
  restoration, generative modeling).
]

// ───────────────────────────────── publications ─────────────────────────────

#section[Publications]

#entry(
  [*Physics-Based Data Synthesis and Diffusion for Image Restoration*],
  [Under review],
)
#items(
  [Co-first author; sole developer of the data-synthesis pipeline. Title and venue omitted to
   preserve double-blind review.],
)

// ───────────────────────────────── research ─────────────────────────────────

#section[Research experience]

#entry(
  [*Research Intern* — VILAB, Hanyang University],
  [Aug 2026 -- present],
  detail: [Seoul, South Korea · Advisor: Prof. Tae Hyun Kim],
)
#items(
  [*Idea:* Conceived and led the paper's data contribution: identified ISP
   nonlinearity as an underexplored bottleneck in synthetic sRGB restoration
   data and proposed transferring linear-light RAW synthesis to the sRGB
   domain.],
  [*Simulator:* Built the physics-based RAW-to-sRGB simulator from scratch
   (Python, LibRaw, CIE XYZ, Adobe DNG SDK): optical degradations and a
   randomized ISP, generating training pairs from RAW photos and HDR panoramas.],
  [*Ablations:* Isolated linear-light vs. sRGB data synthesis under matched
   degradation strength: consistent PSNR gains across real-world benchmarks,
   including when retraining published restoration architectures on our
   synthetic data.],
  [*Model analysis:* Diagnosed restoration failure modes in a pixel-space
   diffusion transformer and prototyped a corrective module that directly
   informed the final refinement architecture.],
)

// ───────────────────────────────── education ────────────────────────────────

#section[Education]

#entry(
  [*CentraleSupélec*, Université Paris-Saclay — M.Eng. (_Diplôme d'Ingénieur_)],
  [2024 -- 2028],
  detail: [Coursework in machine learning, deep learning, statistics, optimization and health data science.],
)
#items(
  [Current GPA: 3.69 / 4.0.],
)

#entry(
  [*Hanyang University* — Exchange student],
  [Mar -- Jul 2026],
)
#items(
  [GPA: 4.10 / 4.50.],
)

#entry(
  [*Lycée Kléber* — CPGE PC\*],
  [2022 -- 2024],
  detail: [Two-year intensive preparation for the French _grandes écoles_ entrance examinations.],
)
#items(
  [Admitted to *École Polytechnique*, CentraleSupélec and Mines Paris -- PSL.],
)

#entry(
  [*Deutsch-Französisches Gymnasium* (DFG/LFA) — Bilingual French--German _Abitur_],
  [2015 -- 2022],
  detail: [Majors: mathematics, biology, chemistry.],
)
#items(
  [Final grade: 1.0 / 1.0 (highest attainable).],
)

// ───────────────────────────────── projects ─────────────────────────────────

#section[Selected projects]

#entry(
  [*Diffusion models from scratch* — DDPM, DDIM, classifier-free guidance],
  [2026],
)
#items(
  [Implemented DDPM in PyTorch (U-Net on MNIST); ablated time conditioning and
   the simple loss vs. ELBO weighting.],
  [Added DDIM's deterministic sampler (comparable fidelity in 5× fewer sampling
   steps) and classifier-free guidance.],
)

#entry(
  [*Gap-safe screening for the LASSO* — solver for the $p >> n$ regime],
  [2026],
)
#items(
  [Built the duality-gap safe region of Fercoq, Gramfort & Salmon (ICML 2015)
   into a coordinate-descent solver, deriving the dual problem and using the gap
   as the stopping criterion.],
  [On the Leukemia dataset, cut solver runtime from 10 min to 80 s
   (\~7.5× speedup) in pure NumPy, matching scikit-learn's regularization path.],
)

#entry(
  [*Multimodal genomic biomarkers for pediatric brain tumors* — CentraleSupélec],
  [2025],
)
#items(
  [Compared sparse classification methods: LASSO logistic regression, sparse
   discriminant analysis, SGCCA, on joint gene-expression and DNA-alteration
   data.],
  [Narrowed 15,000 genomic variables down to a small set of
   interpretable biomarkers per tumor class.],
)

// ───────────────────────────────── writing ──────────────────────────────────

#section[Technical writing]

#set text(size: 10.1pt)
#link("https://thetrigun99.github.io")[*thetrigun99.github.io*] — Notes on machine
learning and generative modeling, in French and English. Each post pairs the
derivation with a from-scratch implementation
(#link("https://github.com/TheTrigun99/ProjectsDL")[github.com/TheTrigun99/ProjectsDL]):
Ridge and LASSO regression, gap-safe screening, Word2Vec, DDPM/DDIM.

// ───────────────────────────────── skills ──────────────────────────────────

#section[Skills]

#grid(
  columns: (auto, 1fr),
  column-gutter: 0.9em,
  row-gutter: 0.45em,
  text(size: 10.1pt)[*Programming*],
  text(size: 10.1pt)[Python (PyTorch, NumPy, pandas, scikit-learn), LibRaw, Adobe DNG SDK, R, LaTeX, Git],

  text(size: 10.1pt)[*Methods*],
  text(size: 10.1pt)[Deep learning, generative modeling (diffusion, flow
  matching), convex optimization, sparse and high-dimensional statistics],

  text(size: 10.1pt)[*Languages*],
  text(size: 10.1pt)[French (native), German (fluent, C1 certified), English (fluent)],
)
