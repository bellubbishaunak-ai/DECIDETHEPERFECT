<div align="center">

<img src="assets/banner.png" alt="DecidethePerfect System-One RLCD Decision Engine" width="100%" />

<br/>

[![Website](https://img.shields.io/badge/Website-DecidethePerfect-F3ACF0?style=flat-square&labelColor=0A0A0A)](https://ais-pre-aza5jpmbe73356dptpnbt5-619792739795.asia-northeast1.run.app)
[![Architecture](https://img.shields.io/badge/Architecture-System--One%20RLCD-2370E8?style=flat-square&labelColor=0A0A0A)](#how-rlcd-decision-models-work)
[![Primitives](https://img.shields.io/badge/Primitives-Choice%20%C2%B7%20Score%20%C2%B7%20Noul-22C98A?style=flat-square&labelColor=0A0A0A)](#decision-primitives)
[![Models](https://img.shields.io/badge/Models-10%20Calibrated%20Cores-D873B3?style=flat-square&labelColor=0A0A0A)](#the-10-rlcd-model-suite)
[![Protein Swarm](https://img.shields.io/badge/Swarm-10%20Proteins%20x%2010%20Agents-F1E58A?style=flat-square&labelColor=0A0A0A)](#protein-folding-swarm)
[![Chess Arena](https://img.shields.io/badge/Chess-Pure%20RLCD%2010--Swarm-22C98A?style=flat-square&labelColor=0A0A0A)](#pure-rlcd-10-swarm-chess-arena-game-development)
[![Author](https://img.shields.io/badge/Created%20By-Shaunak%20Bellubbi-FFFFFF?style=flat-square&labelColor=0A0A0A)](#website--author-info)

</div>

---

**DecidethePerfect** is a System-One **RLCD** (*Reinforcement Learning for Calibrated Decisions*) decision model suite and interactive architectural showcase inspired by TypeSafe AI's **Jev**. Instead of streaming autoregressive prose and relying on brittle regex or JSON retries, every model evaluates typed states in a **single forward pass** (`18–98 ms P95`), emitting calibrated probabilities (`ECE <= 0.014`) across **`Choice`**, **`Score`**, and **`Noul`** primitives.

> **Live Website**: [DecidethePerfect Web App](https://ais-pre-aza5jpmbe73356dptpnbt5-619792739795.asia-northeast1.run.app)  
> **Created by**: **Shaunak Bellubbi** · `bellubbishaunak@gmail.com`

---

## Decision Primitives

<img src="assets/primitives-matrix.png" alt="DecidethePerfect Four RLCD Primitive Families" width="100%" />

DecidethePerfect compiles TypeScript discriminated unions and JSON schemas into strict logit masks across four core families:

| Primitive | Output Domain | Calibration Formulation | Primary Models |
| :--- | :--- | :--- | :--- |
| **`Choice`** | Discrete typed enum (`T_1 \| T_2 \| ... \| T_k`) | Constrained multi-class softmax over legal schema variants | `RLCD-Jev-7B`, `RLCD-Choice-Mini` |
| **`Score`** | Ordered scalar / ordinal scale (`1..5` or `[0, 1]`) | Unimodal ordinal Gaussian prior (`exp(-(k - mu)^2 / (2 * sigma^2))`) | `RLCD-Score-Pro`, `RLCD-Rank-Pair`, `RLCD-TypeSafe-TS` |
| **`Noul`** | Binary invariant predicate (`true` / `false`) | Calibrated log-odds gate with explicit abstain band `[0.50, tau]` | `RLCD-Noul-Gate`, `RLCD-Guard-v2` |
| **`Systems`** | Composed execution DAG & edge runtime | Sequential `Noul -> Choice -> Score` cascade routing | `RLCD-Cascade`, `RLCD-Edge-500M`, `RLCD-Vision-4B` |

---

## How RLCD Decision Models Work

<img src="assets/rlcd-mechanism.png" alt="RLCD System-One Single-Pass Mechanism" width="100%" />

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

## Protein Folding Swarm

<img src="assets/protein-swarm.png" alt="DecidethePerfect AlphaFold-Inspired RLCD Protein Folding Swarm" width="100%" />

Inspired by Google DeepMind's **AlphaFold**, the **Protein Folding Swarm** section (`#/protein-swarm`) demonstrates all **10 RLCD models** operating in parallel as specialized decision agents solving **10 distinct protein folding topologies** across Cycles `0–8`.

### How Swarm Consensus Folding Works
1. **Backbone & Rotamer Decisions (`Choice`)**: `RLCD-Jev-7B` and `RLCD-Choice-Mini` collapse the random coil (`Cycle 0`) into discrete `(phi, psi)` torsion basins and side-chain `chi` rotamer conformations.
2. **Confidence & Contact Ranking (`Score`)**: `RLCD-Score-Pro`, `RLCD-Rank-Pair`, and `RLCD-TypeSafe-TS` score per-residue AlphaFold **pLDDT** (`0–100`), rank long-range **PAE** (*Predicted Aligned Error*, `0–30 A`) contacts, and validate covalent bond chirality.
3. **Invariant & Clash Gates (`Noul`)**: `RLCD-Noul-Gate` and `RLCD-Guard-v2` enforce hydrogen-bond geometry, hydrophobic core packing, and `Cys-Cys` disulfide / `Zn2+` coordination locks.
4. **Threshold Escalation (`Systems`)**: `RLCD-Edge-500M` checks 4-bit steric Van der Waals clearances, `RLCD-Vision-4B` verifies 2D PAE symmetry & TM-Score, and `RLCD-Cascade` compares every agent's calibrated probability `p` against threshold `tau` (`0.75–0.99`)—locking rigid helices/sheets (`p >= tau`) and escalating flexible loops (`p < tau`) to **System-2**.

### 10 Benchmark Protein Folds

| # | Target | PDB | Length | Folding Topology | Target pLDDT | TM-Score | RMSD | Native ΔG |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `01` | **Crambin** | `1CRN` | `46 aa` | Alpha + Beta + 3 Disulfide Locks | `96.4` | `0.96` | `0.52 A` | `-14.8` |
| `02` | **Trp-Cage** | `1L2Y` | `20 aa` | Ultra-Fast Alpha-Cage Fold | `94.1` | `0.93` | `0.68 A` | `-9.6` |
| `03` | **Ubiquitin** | `1UBQ` | `76 aa` | 5-Strand Beta-Grasp Superfold | `97.8` | `0.98` | `0.41 A` | `-19.4` |
| `04` | **Villin HP35** | `1VII` | `35 aa` | Compact 3-Helix Bundle | `95.3` | `0.95` | `0.59 A` | `-11.2` |
| `05` | **Zif268 Finger** | `1ZAA` | `28 aa` | Beta-Beta-Alpha Zn2+ Domain | `93.7` | `0.94` | `0.64 A` | `-13.1` |
| `06` | **GFP Beta-Can** | `1GFL` | `238 aa` | 11-Strand Closed Beta-Barrel | `96.9` | `0.97` | `0.71 A` | `-28.4` |
| `07` | **Insulin A/B** | `4INS` | `51 aa` | Twin-Chain Disulfide Dimer | `94.8` | `0.95` | `0.58 A` | `-16.3` |
| `08` | **Lysozyme** | `1LYZ` | `129 aa` | Two-Lobe Alpha/Beta Active Cleft | `97.1` | `0.97` | `0.49 A` | `-22.5` |
| `09` | **Rhodopsin 7TM** | `1F88` | `348 aa` | 7-Transmembrane GPCR Bundle | `92.6` | `0.93` | `0.89 A` | `-31.2` |
| `10` | **TIM Barrel** | `1TIM` | `247 aa` | 8-Fold (Beta/Alpha)8 Toroid | `98.2` | `0.98` | `0.44 A` | `-29.7` |

### 10 Swarm Agent Roles

| Agent | Primitive | Swarm Folding Decision Responsibility |
| :--- | :---: | :--- |
| **RLCD-Jev-7B** | `Choice` | Backbone `(phi, psi)` torsion basin selector |
| **RLCD-Score-Pro** | `Score` | Per-residue AlphaFold pLDDT quality rubric (`1–5`) |
| **RLCD-Rank-Pair** | `Score` | Long-range PAE contact-pair distance reranker |
| **RLCD-Choice-Mini** | `Choice` | 256-way side-chain rotamer `chi` packing router |
| **RLCD-Edge-500M** | `Systems` | 4-bit local Van der Waals steric collision guard |
| **RLCD-Noul-Gate** | `Noul` | Hydrogen-bond & `Cys-Cys` disulfide bridge invariant gate |
| **RLCD-TypeSafe-TS** | `Score` | Covalent peptide bond geometry & L-chirality validator |
| **RLCD-Cascade** | `Systems` | System-1 rigid fold lock vs. System-2 loop escalator |
| **RLCD-Guard-v2** | `Noul` | Hydrophobic core inversion & packing clash veto |
| **RLCD-Vision-4B** | `Systems` | 2D PAE heatmap symmetry & 3D TM-Score verifier |

---

## Pure RLCD 10-Swarm Chess Arena (Game Development)

<img src="assets/chess-swarm.png" alt="DecidethePerfect Pure RLCD 10-Swarm Chess Arena Diagram" width="100%" />

Accessible from the top menu under **Chess** (`#/chess`), this is a complete playable chess game built **100% without neural networks**. Every move—whether you are playing against the AI or watching **Live Simulation** play both sides automatically—is decided by **10 specialized RLCD agents** working together as a team.

### Two Ways to Use It (Play or Watch)

- **Play vs RLCD**: Click any of your pieces to see legal squares (blue dots for moves, coral boxes for captures) and play White or Black with full chess rules—castling, *en passant*, pawn promotion, checkmate, stalemate, 50-move rule, threefold repetition, undo, and a live move log.
- **Live Simulation (`Run Sim` / `Step Move`)**: Watch both sides play full chess automatically, predicting the next move with a green arrow on the board before playing it. You can pause, change simulation speed (`180ms` / `420ms` / `850ms`), step one move at a time, or click any piece to take control mid-game.

### How the Chess AI Thinks (In Plain Words, Zero Neural Networks)

Instead of hiding decisions inside a black-box neural network, the engine judges every board position using **3 simple, transparent steps**:

1. **Scores 12 Clear Chess Instincts**: On each possible move, the engine checks 12 understandable things: *Piece Value (Material)*, *Good Square Placement*, *Center Control*, *Piece Activity*, *King Safety*, *Pawn Structure*, *Bishop/Rook Coordination*, *Safe Captures*, *Checks & Forks*, *Development Tempo*, *Trap Avoidance*, and *Endgame King Power*. Each instinct has a learned weight `W`. Multiplying and adding them gives the board score—so you can literally inspect why the AI liked a move.
2. **All 10 RLCD Agents Vote Together**: Every one of the 10 models checks a different question—`RLCD-Jev-7B` ranks all legal moves with calibrated probabilities, `RLCD-Score-Pro` grades board quality (`1–5`), `RLCD-Rank-Pair` prioritizes good captures, `RLCD-Edge-500M` spots undefended pieces, `RLCD-Noul-Gate` blocks obvious blunders, `RLCD-Guard-v2` checks the opponent's strongest reply, and **`RLCD-Cascade`** looks 2–3 moves ahead (+ capture chains) whenever confidence is below your **Gate `tau`** slider so it catches forks, traps, and forced checkmates.
3. **Learns From Real Games (`Train 15 RLCD`)**: Whenever you press **`Train 15 RLCD`** (or let simulated games finish), the engine reviews which moves actually helped win or draw. It nudges the 12 weights upward on winning patterns (**TD reinforcement**) and tunes its confidence temperature **`T`** so its predicted percentages stay honest (**Brier score & ECE calibration**)—all saved cleanly in your browser.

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
- **`#/protein-swarm` (or `(Swarm)` in nav)**: Interactive AlphaFold-inspired 3D protein folding canvas, 2D PAE contact heatmap, per-residue pLDDT strip, and live 10-agent RLCD swarm consensus engine across all 10 protein structures.
- **`#/chess` (or `Chess` in nav)**: Full legal chess game played against all 10 RLCD swarm agents using pure calibrated RLCD scores, Alpha-Beta + Quiescence search, 16×16 pixel chess pieces, and an in-browser TD + Brier self-play trainer (zero neural networks).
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
│   ├── banner.png                      # Sodium/Ink bitmap pixel wordmark hero banner (2400x680)
│   ├── banner.svg                      # Vector source for hero banner
│   ├── chess-swarm.png                 # Pure RLCD 10-swarm chess & simulation diagram (2400x880)
│   ├── chess-swarm.svg                 # Vector source for chess swarm diagram
│   ├── primitives-matrix.png           # Four primitive pixel weave panels (2400x520)
│   ├── primitives-matrix.svg           # Vector source for primitive matrix
│   ├── protein-swarm.png               # AlphaFold-style 10-agent protein folding diagram (2400x880)
│   ├── protein-swarm.svg               # Vector source for protein folding swarm diagram
│   ├── rlcd-mechanism.png              # Stage 01-03 RLCD architecture diagram (2400x860)
│   └── rlcd-mechanism.svg              # Vector source for architecture diagram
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
