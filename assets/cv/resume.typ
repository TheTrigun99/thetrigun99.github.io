// Damien Aupretre — research resume
// Build: typst compile resume.typ Damien_Aupretre_Resume.pdf

#set page(
  paper: "a4",
  margin: (x: 1.9cm, top: 1.6cm, bottom: 1.5cm),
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
  Engineering student at CentraleSupélec, working towards research in computer
  vision (image restoration, generative modelling). I learn methods by
  reimplementing them from scratch.
]

// ───────────────────────────────── research ─────────────────────────────────

#section[Research experience]

#entry(
  [*Research Intern* — VILAB, Hanyang University],
  [Aug 2026 -- present],
  detail: [Seoul, South Korea · Advisor: Prof. Tae Hyun Kim],
)
#items(
  [Single-image reflection removal: separating the transmitted scene from the
   reflection in a photograph taken through glass.],
)

// ───────────────────────────────── education ────────────────────────────────

#section[Education]

#entry(
  [*CentraleSupélec*, Université Paris-Saclay — M.Eng. (_Diplôme d'Ingénieur_)],
  [2024 -- 2027],
  detail: [Coursework in machine learning, deep learning, statistics, optimisation and health data science.],
)

#entry(
  [*Hanyang University* — Exchange student],
  [Mar -- Jul 2026],
)

#entry(
  [*Lycée Kléber* — CPGE PC\*],
  [2022 -- 2024],
  detail: [Two-year intensive preparation for the French _grandes écoles_ entrance examinations.],
)
#items(
  [Admitted to École Polytechnique, CentraleSupélec and Mines Paris -- PSL.],
)

#entry(
  [*Deutsch-Französisches Gymnasium* (DFG/LFA) — Bilingual French--German _Abitur_],
  [2015 -- 2022],
  detail: [Final grade 1.0 / 1.0 (highest attainable). Majors: mathematics, biology, chemistry.],
)

// ───────────────────────────────── projects ─────────────────────────────────

#section[Selected projects]

#entry(
  [*Diffusion models from scratch* — DDPM, DDIM, classifier-free guidance],
  [2026],
)
#items(
  [Implemented denoising diffusion in PyTorch, with a U-Net
   denoiser trained on MNIST.],
  [Studied the model by ablation rather than by scaling it: trained the denoiser
   with the time conditioning removed, and compared the simple loss against the
   ELBO weighting.],
  [Implemented DDIM's deterministic sampler, reaching comparable fidelity in a
   fifth of the sampling steps, and added classifier-free guidance for
   class-conditional generation.],
)

#entry(
  [*Gap-safe screening rules for the LASSO* — paper reproduction],
  [2026],
)
#items(
  [Reproduced Fercoq, Gramfort & Salmon, _Mind the Duality Gap: Safer Rules for
   the Lasso_ (ICML 2015): safe screening driven by the duality gap, inside a
   coordinate-descent solver.],
  [On the Leukemia dataset, cut solver runtime from ten minutes to eighty
   seconds in pure NumPy, matching scikit-learn's regularisation path.],
)

#entry(
  [*Multimodal genomic biomarkers for paediatric brain tumours* — CentraleSupélec],
  [2025],
)
#items(
  [Compared sparse classification methods: LASSO logistic regression, sparse
   discriminant analysis, SGCCA, on joint gene-expression and DNA-alteration
   data.],
  [Narrowed fifteen thousand genomic variables down to a small set of
   interpretable biomarkers per tumour class.],
)

#entry(
  [*Word2Vec skip-gram with negative sampling, from scratch*],
  [2025],
)
#items(
  [Implemented the full training pipeline, replacing the intractable
   full-vocabulary softmax with negative sampling.],
)

#entry(
  [*TIPE* — independent experimental physics project, Lycée Kléber],
  [2023],
)
#items(
  [Modelled the ejection of a ping-pong ball from a water-filled cup, from
   capillarity and buoyancy.],
)

// ───────────────────────────────── writing ──────────────────────────────────

#section[Technical writing]

#set text(size: 10.1pt)
#link("https://thetrigun99.github.io")[*thetrigun99.github.io*] — Notes on machine
learning and generative modelling, in French and English. Each post pairs the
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
  text(size: 10.1pt)[Python (PyTorch, NumPy, pandas), R, LaTeX, Git],

  text(size: 10.1pt)[*Methods*],
  text(size: 10.1pt)[Deep learning, generative modelling (diffusion, flow
  matching), convex optimisation, sparse and high-dimensional statistics],

  text(size: 10.1pt)[*Languages*],
  text(size: 10.1pt)[French (native), German (fluent, C1 certified), English (fluent)],
)
