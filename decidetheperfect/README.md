<div align="center">

![DecidethePerfect — System-One RLCD Decision Engine](assets/banner.svg)

<br/>

[![Website](https://img.shields.io/badge/Website-DecidethePerfect-F3ACF0?style=flat-square&labelColor=0A0A0A)](https://ais-pre-aza5jpmbe73356dptpnbt5-619792739795.asia-northeast1.run.app)
[![Architecture](https://img.shields.io/badge/Architecture-System--One%20RLCD-2370E8?style=flat-square&labelColor=0A0A0A)](#how-rlcd-decision-models-work)
[![Primitives](https://img.shields.io/badge/Primitives-Choice%20%C2%B7%20Score%20%C2%B7%20Noul-22C98A?style=flat-square&labelColor=0A0A0A)](#decision-primitives)
[![Models](https://img.shields.io/badge/Models-10%20Calibrated%20Cores-D873B3?style=flat-square&labelColor=0A0A0A)](#the-10-rlcd-model-suite)
[![Author](https://img.shields.io/badge/Created%20By-Shaunak%20Bellubbi-FFFFFF?style=flat-square&labelColor=0A0A0A)](#website--author-info)

</div>

---

**DecidethePerfect** is a System-One **RLCD** (*Reinforcement Learning for Calibrated Decisions*) decision model suite and interactive architectural showcase inspired by TypeSafe AI's **Jev**. Instead of streaming autoregressive prose and relying on brittle regex or JSON retries, every model evaluates typed states in a **single forward pass** (`18–98 ms P95`), emitting calibrated probabilities (`ECE <= 0.014`) across **`Choice`**, **`Score`**, and **`Noul`** primitives.

> **Live Website**: [DecidethePerfect Web App](https://ais-pre-aza5jpmbe73356dptpnbt5-619792739795.asia-northeast1.run.app)  
> **Created by**: **Shaunak Bellubbi** · `bellubbishaunak@gmail.com`

---

## Decision Primitives

![DecidethePerfect Four RLCD Primitive Families](assets/primitives-matrix.svg)

DecidethePerfect compiles TypeScript discriminated unions and JSON schemas into strict logit masks across four core families:

| Primitive | Output Domain | Calibration Formulation | Primary Models |
| :--- | :--- | :--- | :--- |
| **`Choice`** | Discrete typed enum (`T_1 \| T_2 \| ... \| T_k`) | Constrained multi-class softmax over legal schema variants | `RLCD-Jev-7B`, `RLCD-Choice-Mini` |
| **`Score`** | Ordered scalar / ordinal scale (`1..5` or `[0, 1]`) | Unimodal ordinal Gaussian prior (`exp(-(k - mu)^2 / (2 * sigma^2))`) | `RLCD-Score-Pro`, `RLCD-Rank-Pair`, `RLCD-TypeSafe-TS` |
| **`Noul`** | Binary invariant predicate (`true` / `false`) | Calibrated log-odds gate with explicit abstain band `[0.50, tau]` | `RLCD-Noul-Gate`, `RLCD-Guard-v2` |
| **`Systems`** | Composed execution DAG & edge runtime | Sequential `Noul -> Choice -> Score` cascade routing | `RLCD-Cascade`, `RLCD-Edge-500M`, `RLCD-Vision-4B` |

---

## How RLCD Decision Models Work

![RLCD System-One Single-Pass Mechanism](assets/rlcd-mechanism.svg)

Traditional Large Language Models treat every software decision as an open-ended text generation loop (`O(T)` sequential token decoding), causing variable latency, invalid schemas, and overconfident hallucinations. **DecidethePerfect** replaces prose decoding with five interlocking mechanisms:

### 1. Single-Pass Non-Autoregressive Inference (`O(1)` Decode)
Decision heads do not generate conversational tokens one by one. In **Stage 01–02**, the tokenized JSON payload and compiled question schema undergo a single Transformer forward pass, projecting final hidden state embeddings directly onto a compact decision head (`K` variants instead of a 128k-token vocabulary). This cuts tail latency to **18–98 ms P95**.

### 2. Compile-Time TypeSafe Logit Masking
Schemas defined in [`schemas/`](./schemas/) (`Choice`, `Score`, `Noul`) compile into strict logit masks before runtime. All vocabulary logits outside valid enum variants, ordinal levels, or boolean bounds are masked to `-Infinity`. Output schema conformance is **100%** with zero JSON repair loops.

### 3. Calibration via Proper Scoring Rules (RLCD vs. RLHF)
Standard human-preference RLHF rewards assertive-sounding responses, which pushes softmax probabilities toward `0.99` even when the model is guessing. **Reinforcement Learning for Calibrated Decisions (RLCD)** replaces preference tuning with proper scoring rules—specifically **Brier Score** and regularized **Log-Loss** post-training:

```text
L_Brier(p, y) = sum_i (p_i - y_i)^2        ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
```

Because proper scoring rules strictly penalize overconfident errors, when `RLCD-Jev-7B` outputs probability **`p = 0.92`**, held-out empirical accuracy sits within **`±0.014` (1.4% ECE)**.

### 4. Unimodal Monotonic Constraints (`Score`)
Unlike vanilla classifiers that treat `1..5` severity ratings as unrelated labels, **`Score`** enforces unimodal probability decay around latent severity `mu`:

```text
P(Score = k | x) = softmax( -(k - mu(x))^2 / (2 * sigma(x)^2) )
```

Ambiguous telemetry increases spread `sigma(x)` smoothly across adjacent levels (`3` and `4`), preserving ordinal continuity while accurately signaling uncertainty.

### 5. Confidence Threshold Routing & System-2 Escalation
Because probabilities match real accuracy, downstream code enforces a hard confidence boundary **`tau`** (default **`0.92`**):

- **Branch A — Deterministic System-1 Execution (`max(P) >= tau`)**: Handled ~84% of the time in `18–98 ms` locally with deterministic provenance.
- **Branch B — Calibrated Abstention & System-2 Cascade (`max(P) < tau`)**: Uncertain tail states are never guessed silently; `RLCD-Cascade` routes them cleanly to heavy System-2 reasoning models or human review, reducing inference cluster spend by up to **6.4x**.

### 6. 4-Bit Quantization-Aware Boundary Preservation
`RLCD-Edge-500M` distills decision boundaries using **Quantization-Aware Training (QAT)** down to 4-bit integer weights (`512 KB` active footprint), preserving **98.7%** of calibration fidelity for browser workers and edge nodes at **18 ms P95**.

---

## The 10 RLCD Model Suite

| ID | Model | Role | Primitive | P95 Latency | Calibration (ECE) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `01` | **RLCD-Jev-7B** | Flagship System-One Core | `Choice` | `98 ms` | `0.014` |
| `02` | **RLCD-Score-Pro** | Ordinal Severity Evaluator | `Score` | `84 ms` | `0.012` |
| `03` | **RLCD-Rank-Pair** | Calibrated Action Reranker | `Score` | `68 ms` | `0.016` |
| `04` | **RLCD-Choice-Mini** | Ultra-Fast 256-Way Tool Router | `Choice` | `42 ms` | `0.019` |
| `05` | **RLCD-Edge-500M** | 4-Bit Local Edge Classifier | `Systems` | `18 ms` | `0.024` |
| `06` | **RLCD-Noul-Gate** | Binary Predicate Verifier | `Noul` | `29 ms` | `0.009` |
| `07` | **RLCD-TypeSafe-TS** | Zod / Union Schema-Compiled Engine | `Score` | `65 ms` | `0.015` |
| `08` | **RLCD-Cascade** | System-1 / System-2 Threshold Escalator | `Systems` | `34 ms` | `0.013` |
| `09` | **RLCD-Guard-v2** | Inline Prompt Injection & Policy Judge | `Noul` | `51 ms` | `0.011` |
| `10` | **RLCD-Vision-4B** | Multimodal Pixel & UI Assertion Model | `Systems` | `74 ms` | `0.021` |

---

## Website & Author Info

| Field | Details |
| :--- | :--- |
| **Project Name** | **DecidethePerfect** |
| **Created By** | **Shaunak Bellubbi** |
| **Contact Email** | `bellubbishaunak@gmail.com` |
| **Shared Web App URL** | https://ais-pre-aza5jpmbe73356dptpnbt5-619792739795.asia-northeast1.run.app |
| **Development Preview** | https://ais-dev-aza5jpmbe73356dptpnbt5-619792739795.asia-northeast1.run.app |
| **Design Grammar** | Sodium `#F3ACF0` · Ink `#0A0A0A` · Paper `#FFFFFF` · 7×9 Bitmap Type · Crisp `0px` Grid |

### Interactive Routes Built Into the Website

- **`#/` (Front Page & Primitives Workbench)**: Animated morphing particle hero, live runtime clock, interactive 4-primitive weave cards, and an interactive **JSON File Tree & Primitive Workbench** where users edit `payload.json`, slide confidence threshold `p`, and run `Choice`, `Score`, `Noul`, or composed `Systems` inference live.
- **`#/pipeline`**: 3-stage interactive CSS grid timeline & tabular execution trace across Core Lane A and Edge Lane B, with custom stack builder and `.json` manifest export.
- **`#/models` & `#/models/:id`**: All 10 RLCD models rendered with 32×32 interactive pixel-grid emblems and a live quantization scrubber (`2-bit` to `FP16`).
- **`#/benchmarks` & `#/benchmarks/:id`**: Full-text searchable, sortable table of 18 RLCD calibration benchmarks and trace specs.
- **`#/architecture`**: Interactive clickable floorplan blueprint of the RLCD Core Engine modules and System-2 escalation bus.
- **`#/deploy`**: Live 640-cell cluster capacity grid, interactive node allocator, and engineering FAQ.
- **`#/schema`**: Interactive 16×16 pixel sprite editor and printable `320 × 480` SVG schema spec card exporter.

---

## Repository File Structure

```text
decidetheperfect/
├── index.html                          # Full interactive DecidethePerfect SPA + RLCD Workbench
├── index.css                           # Global entry stylesheet
├── metadata.json                       # Application metadata
├── package.json                        # Vite build & TypeScript check scripts
├── tsconfig.json                       # TypeScript compiler configuration
├── vite.config.ts                      # MPA Vite bundler & static asset sync plugin
├── README.md                           # Documentation, RLCD mechanisms & graphic diagrams
├── assets/
│   ├── banner.svg                      # Sodium/Ink bitmap pixel wordmark hero banner
│   ├── primitives-matrix.svg           # Four primitive pixel weave panels (Choice/Score/Noul/Systems)
│   └── rlcd-mechanism.svg              # Stage 01-03 RLCD architecture & System-2 cascade diagram
└── schemas/
    ├── decidetheperfect.config.json    # Root runtime configuration & calibration targets
    ├── primitives/
    │   ├── choice.schema.json          # Choice discrete enum union schema
    │   ├── score.schema.json           # Score monotonic 1-5 severity rubric schema
    │   └── noul.schema.json            # Noul binary boolean invariant schema
    └── systems/
        └── pipeline.rlcd.json          # Sequential Noul -> Choice -> Score orchestration manifest
```

---

## Local Development & GitHub Publishing

### Run Locally

```bash
npm install
npm run dev
# Opens at http://localhost:3000
```

### Build & Typecheck

```bash
npm run lint
npm run build
```

### Publish to GitHub

From inside the `decidetheperfect/` folder (or the root workspace):

```bash
git init
git add .
git commit -m "Initial commit: DecidethePerfect System-One RLCD suite"
git branch -M main
git remote add origin https://github.com/<your-username>/DecidethePerfect.git
git push -u origin main
```

---

<div align="center">
  <strong>Created by Shaunak Bellubbi</strong> · DecidethePerfect RLCD v1.0
</div>
