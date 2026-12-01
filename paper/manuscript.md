# Trading Accuracy for Structure: An Audited Multi-Species Benchmark of Latent Neural Ordinary Differential Equations for Plant Growth Forecasting

## Abstract

Latent Neural Ordinary Differential Equations (NODEs) offer an appealing inductive bias for biological modeling, yet whether their inherent continuous formulation outperforms discrete sequence models under controlled conditions remains unmeasured. We evaluate a species-conditioned latent NODE against discrete LSTM and persistence baselines on an audited benchmark of 1,645 plant-canopy growth trajectories across ten species with strict tray-disjoint data splits. Contrary to common assumptions, a discrete LSTM achieves superior forecasting accuracy across all held-out species, maintaining its advantage even when initial context frames were excluded from scoring. We trace this performance gap to two structural bottlenecks: reliance on a frozen species-embedding table for taxonomic differentiation and residual suppression of parametric growth dynamics. Counterfactual substitution proves that while the decoder can represent offline-fitted biological curves, end-to-end training bypasses constrained mechanistic heads in favor of unconstrained neural residuals. Nevertheless, the continuous formulation yields distinct structural utility: anchoring parameters to offline growth fits improves in-distribution accuracy across all five folds, and fine-tuning only the species parameter embeddings for 20 epochs enables rapid adaptation to unseen taxa. Finally, our benchmark audit reveals that standard batched ODE integration across a shared temporal grid artificially inflated headline accuracy by approximately twofold, underscoring the necessity of evaluating each trajectory on its native timestamps. A continuous-time formulation trades raw point accuracy for parameter interpretability, counterfactual intervention, and lightweight adaptation, and we quantify the cost of that trade species by species.

## 1. Introduction

Modern high-throughput plant phenotyping no longer assesses crop performance through destructive, single-point manual harvests. Automated greenhouse camera gantries and aerial drone surveys now film individual plants across time, capturing continuous developmental trajectories across the entire vegetative lifespan [kurimayya2025, vandijk2021]. Large-scale benchmarks such as the Moving Fields Weed Dataset [genze2024] exemplify this shift, tracking plant bounding-box series across 28 crop and weed species. This shift matters because static measurements cannot capture growth-rate dynamics or support forecasting of future canopy development [chen2026]. In precision weed management and smart agriculture, modeling these continuous growth curves directly enables early forecasting of mature canopy coverage, quantification of weed-crop competition thresholds, and non-destructive estimation of projected canopy area.

However, translating automated image streams into reliable biological forecasts faces an unavoidable obstacle: practical agriculture sampling is inherently irregular. Aerial flights are grounded by adverse weather, smart-tray gantries experience operational maintenance, and diurnal lighting cycles produce uneven observation schedules with multi-day data gaps. Standard temporal machine learning architectures such as Long Short-Term Memory networks (LSTMs) and Gated Recurrent Units (GRUs) operate like discrete "flipbooks". They assume observations arrive at uniform, steady intervals, forcing practitioners to rely on artificial data padding or heuristic interpolation schemes that risk distorting true developmental kinetics [rubanova2019].

Continuous-time dynamical models, specifically latent Neural Ordinary Differential Equations (NODEs) [chen2018, rubanova2019], offer an appealing mathematical alternative. Rather than jumping in discrete steps, a continuous-time model treats plant growth as a continuous physical process, integrating developmental trajectories smoothly across native sensor timestamps. Beyond handling missing or irregular time intervals, continuous architectures offer a critical advantage for plant biology: their underlying equations can be structurally anchored to classical ecological growth laws, such as the Verhulst logistic model [yu2026, growthlibrary2023]. This raises the prospect of "gray-box" machine learning—models where internal states correspond to familiar physiological indicators, such as the intrinsic canopy expansion rate ($r$) and the environmental carrying capacity ceiling ($K$), rather than uninterpretable mathematical coordinates. Such interpretability is increasingly demanded of machine learning in agriculture, where black-box predictions alone offer limited value for biological inference [ryo2022, mostafa2023].

Yet, whether this theoretical promise survives under realistic phenotyping conditions has remained unmeasured. Deep learning models in agriculture are known to exploit spurious cues, relying on background pixels or site-specific artifacts rather than plant biology, with reported accuracy drops of 15 to 20 percent when evaluation conditions change [springerxai2026]. Two questions therefore remain open. First, forecasting fidelity: when models are trained and tested under strict physical isolation, does a continuous-time model forecast canopy expansion more accurately than a standard discrete sequence model? Second, biological utility and transferability: does the learned representation recover verifiable growth parameters, and does constraining the model with logistic dynamics help or hinder adaptation to weed species it has never seen?

In this paper, we answer both questions usingthrough an audited multi-species benchmark comprising 1,645 individual plant trajectories recorded across 226 imaging trays and ten species, evaluated under a five-fold leave-one-species-out (LOSO) design in which each held-out species is entirely absent from training.

Our first contribution is the benchmark itself. We establish tray-disjoint data partitions that prevent models from exploiting shared micro-environmental conditions between training and test sets, and we score every plant on its native, irregular observation timestamps to eliminate interpolation artifacts.

Second, we report negative results on raw accuracy. A standard LSTM trained on identical splits achieves lower forecast error than the continuous latent ODE across all five held-out species, and retains this advantage even when the early context frames were excluded from scoring.

Third, we investigate the reason for the negative results, and pinpoint two mechanisms that account for the gap. Although the context encoder successfully seperates individual seedling trajectories relative to raw optical inputs (reducing pairwaisxe cosine similarity from 0.88-0.95 to 0.61-0.87), cross-species discrimination is carried almost entirely by the species-embedding table (which lowers cross-species similarity from 0.62-0.73 to 0.46-0.52). Because that embedding row cannot be trained for a held-out taxon, the model lacks a zero-shot taxonomic prior. Furthermore, substituting offline-fitted logistic curves directly into the decoder reduces forecast error across all 25 training seeds (mean reduction 0.2298), proving the decoder has the mathematical capacity to represent true growth. During ordinary end-to-end training, however, the network's unconstrained pathways learn to route around the biologically meaningful parameters, a failure mode we term residual bypass.

Fourth, we quantify that the continuous formulation buys in return. Anchoring the species-level parameters to offline growth-curve fits improves in-distribution accuracy on all five folds. Fine-tuning only those parameter rows for 20 epochs adapts the model to a previously unseen species at a fraction of the original training cost. And because the parameters are physiological quantities, the model supports direct intervention: one can manually lower $r$ or $K$ to simulate stress or resource ceilings, an operation with no analogue in discrete sequence models.

Fifth, we document an evaluation integrity finding with implication beyond this study. The standard practice of batched ODE evaluation across a temporal grid inflated headline accuracy by roughly twofold on four of five folds. We correct this artifact by evaluating each plant track on its own observation times, providing a case study in transparent benchmarking for agricultural AI.

The remainder of the paper is organized around these contributions. Section 2 describes the dataset, trajectory extraction, and the tray-isolated splits that define the benchmark. Section 3 presents the gray-box latent ODE, the logistic parameterization, and the discrete baselines. Section 4 defines the audited evaluation protocol and documents the shared-grid artifact. Section 5 reports the forecasting comparison, the counterfactual diagnostic, and the species-transfer experiments. Section 6 discusses the practical trade-off between predictive accuracy and biological interpretability, along with scientific utility for agricultural time-series modeling.

## 2. Plant Material, Imaging Data, and Benchmark Construction

### 2.1 Plant Material and Imaging Platform

We used the Moving Fields Weed Dataset (MFWD) [genze2024], an open source greenhouse image collection acquired at the Moving Fields phenotyping facility of the Bavarian State Research Center for Agriculture. The dataset comprises 94,321 top-down images tracking more than 5,000 individual plants across 30 taxa: 28 species common to central European arable systems alongside maize (*Zea mays*) and sorghum (*Sorghum bicolor*) cultivars. Plants were grown in microplots (40 x 30 x 22 cm external dimensions) under controlled climatic conditions, with automated watering, weighing, and conveyor-based imaging. Species were selected based on agronomic prevalence in German maize and sorghum fields, commercial seed availability, and suitability for controlled-environment cultivation, with seed sources from breeders in Germany, the Netherlands, and France. Images were captured between June and December 2021 under uniform illumination, spanning developmental stages from cotyledon emergence through reproductive maturity. Camera hardware and spatial resolution specifications are detailed in the primary dataset release [genze2024] [insert camera model and resolution from genze paper].

From the 30 available taxa, we retained the ten species yielding at least 120 usable growth trajectories after quality control (Section 2.4), comprising nine weed species and one sorghum cultivar (Table 1). This subset spans six botanical families across both monocotyledonous and eudicotyledonous lineages, providing taxonomic breadth for cross-species generalization testing. Specifically, the five held-out test taxa encompass four eudicot families (Asteraceae, Rubiacaea, Amaeranthaceae, Caryophyllaceae) and one grass (Poaceae), ensuring evaluation across distinct morphological growth habits.

**Table 1.** Retained taxa, usable trajectory counts, and experimental role in the leave-one-species-out (LOSO) evaluation design.

| Eppo Code | Scientific Name | Family | Lineage | Usable Tracks | LOSO Role |
|---|---|---|---|---:|---|
| ARTVU | *Artemisia vulgaris* | Asteraceae | Eudicot | 229 | Held out (Fold 1) |
| GALAP | *Galium aparine* | Rubiaceae | Eudicot | 201 | Held out (Fold 2) |
| CHEAL | *Chenopodium album* | Amaeanthaceae | Eudicot | 164 | Held out (Fold 3) |
| STEME | *Stellaria media* | Caryophyllaceae | Eudicot | 150 | Held out (Fold 4) |
| ALOMY | *Alopecurus myosuroides* | Poaceae | Monocot | 163 | Held out (Fold 5) |
| POANN | *Poa annua* | Poaceae | Monocot | 169 | Training only |
| SOLNI | *Solanum nigrum* | Solanaceae | Eudicot | 169 | Training only |
| ECHCH | *Echinochloa crus-galli* | Poaceae | Monocot | 139 | Training only |
| SORFR | *Sorghum bicolor* cv. KWS Freya | Poaceae | Monocot | 137 | Training only |
| AGRRE | *Elymus repens* | Poaceae | Monocot | 124 | Training only |

### 2.2 Trajectory Extraction and State Representation

Each trajectory corresponds to a unique plant tracking identifier within a single imaging tray as annotated in the MFWD release. To preserve real-world sensor noise, trajectories were neither merged, split, nor gap-filled; naturally fragmented or transiently occluded sequences were retained as recorded. For each bounding-box annotation, pixel width and height were computed as $w = x_{\max} - x_{\min}$ and $h = y_{\max} - y_{\min}$.

At each observation timestamp, the plant was represented by a five-dimensional state vector comprising:

- **Normalized tray coordinates $(x, y)$:** Bounding-box centroids scaled by the per-tray maximum coordinate bounds $[0, 1]$.
- **Scaled canopy dimensions $(\sigma_w, \sigma_h)$:** Bounding-box side lengths rescaled by a fixed divisor ($\sigma_w = w/4$, $\sigma_h = h/4$, in units of px/4) to stabilize numerical integration; physical metric calibration ($\text{cm}^2$) is unavailable in the source annotation.
- **Canopy greenness index ($Z$):** A vegetation color channel derived from the segmented plant mask.

To prevent data leakage from validation or test partitions, aAll state channels were standardized (z-scored) using means and standard deviations computed strictly from the training trays within each cross-validation fold, preventing data leakage from validation or test partitions.

The primary forecasting target was the pair of scaled canopy dimensions $(\sigma_w, \sigma_h)$, with model accuracy evaluation via mean squared error (MSE) averages across both channels. Centroid coordinates $(x, y)$ were excluded from the optimization objective (assigned zero loss weight) to prevent tray-positioning jitter from confounding growth dynamics, while the greenness channel ($Z$) was modeled via an auxiliary physiological head (Section 3). Transient decreases in bounding-box dimensions between consecutive frames—arising from circadian leaf movements (nyctinasty) and camera perspective shifts—were retained without monotonic clipping or penalty constraints.

### 2.3 Biological Time Origin and Sampling Irregularity

To better align trajectories to the development of each species ally rather than to chronologically, timestamps were referencedreferences in hours relative to detected emergence ($t = 0$ hours) rather than days after sowing. Emergence was defined as the first timestamp at which the Savitzky-Golay smoothed bounded-box area (window length 7 frames, polynomial order 2) exceeded 500 $\text{px}^2$; trajectories that never crossed this threshold were anchored to their initial observations. Pre-emergence observations were retained to provide early context, resulting in 2,938 of 63,269 total frames (4.6%) across 833 tracks carrying negative timestamps.

Observation schedules were inherently non-uniform. Across the 1,645 retained trajectories, the 61,624 inter-observation intervals range from 0.06 h to 97.06 h, with a median of 12.08 h (interquartile range: 10.59-14.07 h). Median imaging intervals were 12.1-12.6 h across the nine weed species and 8.53 h for *Sorghum bicolor* (SORFR), whose trays cycled through the imaging chamber at higher frequency. Total trajectory durations spanned 131.2 h to 1,660.8 h (median: 531.1 h). This combination of semi-diurnal imaging and multi-day operations gaps defines the irregular sampling regime evaluated in Section 4.

### 2.4 Inclusion Criteria and Quality Control

To ensure reliable ground-truth curves without synthetic smoothing, trajectories were required to pass four quality-control thresholds:

- A missing-image rate below 0.50
- A terminal bounding-box area exceeding 5,000 $\text{px}^2$ (ensuring measurable vegetative expansion)
- A relative area-noise ratio below 0.30
- A smoothed-area variance of at least 100 $\text{px}^4$

Observation gaps exceeding 24 h were flagged for diagnostic stratification (Section 5) but retained intact. Trajectories containing fewer than 15 valid frames post-filtering were discarded, as were individual observation rows missing timestamps, coordinates, dimensions, or emergence anchors. No upper outlier clipping was applied to canopy dimensions. After filtering, the curated benchmark comprised 1,645 trajectories across 226 imaging trays and ten species (Table 1).

### 2.5 Tray-Disjoint Partitioning and Leave-One-Species-Out Design

Because plants sharing a physical microplot experience identical watering schedules, micro-climate gradients, and conveyor handling, random track-level splitting risks spatial data leakage. Consequently, all data partitions were constructed strictly at the tray level. Within each species and inferred gibberellic acid (GA3) treatment stratum, trays were ranked by usable track count and greedily assigned to the partition farthest below its target allocation (70% training, 15% validation, 15% test). The resulting global split comprised 129 training trays (1,151 tracks; 70.0%), 47 validation trays (253 tracks; 15.4%), and 50 test trays (241 tracks; 14.6%).

To evaluate cross-species generalization, we implemented a five-fold leave-one-species-out (LOSO) protocol. In each fold, all trajectories belonging to the designated held-out species (Table 1) were removed entirely from the training, validation, and in-distribution test splits, and reserved exclusively for zero-shot and few-shot transfer evaluation. Models were trained and tuned solely on the remaining nine taxa (Table 2), simulating the operational scenario in which an automated phenotyping system encounters an uncalibrated weed species.

**Table 2.** Per-fold trajectory counts across partitions following removal of the held-out target species.

| Fold | Held-Out Taxon | Training Tracks | Validation Tracks | In-Distribution Test Tracks | Held-Out Target Tracks |
|---:|---|---:|---:|---:|---:|
| 1 | *Artemisia vulgaris* (ARTVU) | 991 | 219 | 206 | 229 |
| 2 | *Galium aparine* (GALAP) | 1,011 | 223 | 210 | 201 |
| 3 | *Chenopodium album* (CHEAL) | 1,035 | 224 | 222 | 164 |
| 4 | *Stellaria media* (STEME) | 1,048 | 229 | 218 | 150 |
| 5 | *Alopecurus myosuroides* (ALOMY) | 1,040 | 226 | 216 | 163 |

### 2.6 Forecasting Task Definition

For every trajectory, the initial observations in chronological order ($k = 1, 2, 3$) served as the context window provided to the model encoder, while all subsequent observations ($k \ge 4$) constituted the forecast horizon. During training, the active forecast horizon followed a linear curriculum expanding from 30% to 100% of remaining frames between epochs 100 and 250 (Section 3); during validation and testing, models were always evaluated across the complete (100%) trajectory horizon.

Because early context frames are trivially reconstructed by autoencoding architectures, we report prediction error separately over the future forecast segment alone ($k \ge 4$) as well as over the full trajectory ($k \ge 1$), ensuring that context memorization cannot inflate headline forecasting accuracy. All evaluations are computed directly on each individual plant's native timestamps (Section 4).

## 3. Model Architecture and Training Protocol

### 3.1 Hybrid Modeling Overview

To forecast continuous canopy trajectories from irregular sensor observations while retaining biological interpretability, we formulated a gray-box latent Neural Ordinary Differential Equation (NODE) [chen2018, rubanova2019]. Unlike unconstrained black-box neural networks that fit arbitrary functional curves, our architecture pairs classical parametric plant growth laws with continuous-time neural dynamics.

Specifically, an encoder maps initial seedling observations to a latent initial state $h(t_0) \in \mathbb{R}^{64}$, which evolved continuously across arbitrary timestamps via a bounded neural vector field. In the decoder, explicit species-level Gompertz growth curves provide a mechanistic baseline trajectory for canopy size, while a lightweight neural residual pathway captures individual-plant deviations and environmental micro-variations. This decoupled design isolates taxon-wide biological priors from plant-specific residual dynamics.

### 3.2 Multi-Frame Context Encoder

Rather than processing the entire observation sequence with a recurrent recognition network, the encoder ingests only the initial three chronological observations ($k \in \{1, 2, 3\}$) to infer early seedlings vigor and growth momentum:

$$x_{\text{ctx}} = [s_{t_1} \| \tilde{t}_1,\; s_{t_2} \| \tilde{t}_2,\; s_{t_3} \| \tilde{t}_3] \in \mathbb{R}^{18}$$

where $s_{t_k} = (x, y, \sigma_w, \sigma_h, Z)_{t_k} \in \mathbb{R}^5$ denotes the standardized state vector and $\tilde{t}_k = (t_k - t_0) / (t_{\text{end}} - t_0) \in [0, 1]$ denotes normalized track time.

The flattened 18-dimensional context vector is passed through a three-layer Multi-Layer Perceptron (MLP) with hidden width 256 and SiLU activations, followed by a linear projection to $\mathbb{R}^{64}$. We intentionally selected a feedforward MLP over a gated recurrent encoder to preserve unobstructed gradient flow from the trajectory reconstruction loss back to the early seedlings observations. The resulting vector is L2-normalized onto the unit hypersphere ($\|z_0\|_2 = 1$) to prevent magnitude explosion during early training.

To condition the dynamics on taxonomic identity, a learnable species embedding table ($E \in \mathbb{R}^{10 \times 16}$, initialized from $\mathcal{N}(0, 0.1^2)$) is linearly projected to $\mathbb{R}^{64}$ and added to the normalized initial state:

$$h(t_0) = z_0 + W_{\text{spec}} e_c$$

where $c$ indexes the plant taxon. In each leave-one-species-out (LOSO) fold, gradients with respect to the held-out species' embedding row are zeroed throughout training, ensuring that no target-species information leaks into the model prior to transfer evaluation. No individual plant or tray identifiers are provided to the network.

We note that this feedforward context encoder differs from both the ODE-RNN and variational recognition networks proposed by Rubanova et al. [rubanova2019]; we selected a flat MLP over three early frames to preserve unobstructed gradient flow without recurrent gating overhead, an architectural design choice whose impact on representation diversity is examined in Section 5.

### 3.3 Continuous Latent ODE Dynamics

The latent state $h(t) \in \mathbb{R}^{64}$ evolves continuously across normalized track time $\tilde{t} = (t - t_0) / (t_{\text{end}} - t_0) \in [0, 1]$ under a learned vector field. A shared trunk of three linear layers with SiLU activations (width 256) processes the concatenated state-time input $[h(t) \| \tilde{t}]$ and branches into three specialized heads:

- **Rate head ($r_{\text{lat}}$):** Outputs two values bounded via $2\sigma(\cdot)$, governing the expansion rates of the first two latent dimensions.
- **Saturation head ($K_{\text{lat}}$):** Outputs two values bounded to $[0.3, 2.0]$, controlling saturation levels. Importantly, these bounds operate strictly in the dimensionless coordinates of the latent state (where the saturation value is subtracted from the latent coordinate inside the sigmoid below), rather than representing physical pixel bounds or z-scored side lengths. This head was optimized with a reduced learning rate ($10^{-4}$ versus the base $5 \times 10^{-4}$).
- **Residual head:** Evolves the remaining 62 latent dimensions through $3 \tanh(\cdot / 3)$.

The first two latent dimensions evolve according to:

$$\frac{dh_{1:2}}{dt} = \exp(\log\text{scale}) \cdot r_{\text{lat}} \cdot \sigma(K_{\text{lat}} - h_{1:2}) \cdot g_{\text{lag}}(\tilde{t})$$

where $\log\text{scale}$ is initialized at $\log(0.35)$, $\sigma(\cdot)$ denotes the logistic sigmoid, and $g_{\text{lag}}(\tilde{t}) = \sigma((\tilde{t} - t_{\text{lag}}) / \tau)$ is a shared temporal gate with $t_{\text{lag}} = 0$ and $\tau = 0.05$. Two points of precision are essential here: first, $g_{\text{lag}}(\tilde{t})$ operates on the solver's dimensionless unit-interval clock and is distinct from the species-level Gompertz lag $\lambda$ introduced in Section 3.4, which is measured in absolute hours since emergence; second, although the encoder output is L2-normalized, the integrated latent state evolves freely without unit-sphere constraints.

The ODE was integrated using the adaptive Dormand-Prince solver (`dopri5`, relative and absolute tolerance $10^{-6}$) directly on each plant's irregular observation timestamps. Backpropagation proceeds through the solver operations rather than via the adjoint method.

### 3.4 Decoupled Decoder and Parametric Growth Laws

Because canopy greenness ($Z$) exhibits substantially higher measurement noise and missing-frame rates than bounding-box geometry, sharing a single decoder risks corrupting spatial growth trajectories. We therefore decoupled the observation into two independent branches:

- **Geometry Head:** A two-layer SiLU MLP (width 256) mapping $h(t)$ to centroid coordinates and raw size predictions.
- **Physiology Head:** A two-layer SiLU MLP (width 128, dropout 0.2) mapping $[h(t) \| \tilde{t}]$ to the greenness index $Z$.

Each decoded channel passes through a learnable affine calibration layer (scale initialized to 6.0, bias to 0.0) that remained frozen for the first 50 epochs. This warm-up forces the latent ODE to generate meaningful state displacement rather than relying on output amplification.

Following affine calibration, the two canopy size channels are governed by species-specific Gompertz growth laws modulated by a neural residual. In its differential form, $\frac{dN}{dt} = r N \ln(K / N)$, the Gompertz law describes an exponential decay in relative growth rate, with $r$ governing early exponential expansion and $K$ defining the asymptotic plateau. Each of the ten taxa is assigned a six-parameter row storing softplus-transformed growth rates $r$ ($\text{h}^{-1}$), softplus-transformed carrying capacities $K$ (px/4), and unbounded lag parameters $\lambda$ (h) for width and height.

We store $\lambda$ in the Zwietering parameterization, wherein the lag phase is defined via the time-axis intercept of the tangent at the inflection point rather than as the inflection point itself [zwietering1990]. Consequently, the inflection occurs at $t = \lambda + 1/r$, and the parametric growth curve is evaluated as:

$$\text{size}(t) = K \exp\left(-\exp\left(-r(t - \lambda - 1/r)\right)\right)$$

with the inner exponent clipped to $[-60, 60]$ for numerical stability and $t$ expressed in absolute hours since emergence. Outputs are z-scored using the training-tray mean and standard deviation of each fold. This convention matches the offline curve fits used for parameter initialization and counterfactual diagnostics (Section 5), which optimize the inflection time $t_{\text{inf}}$ directly and record the Zwietering lag as $\lambda_{\text{zw}} = t_{\text{inf}} - 1/r$. Because strong empirical correlation between $r$ and $K$ is a well-documented identifiability challenge in Gompertz curve fitting, anchoring these parameters to offline fits provides an important stabilizing baseline.

To capture individual plant deviations from the species law, a residual MLP adds a learned correction to the standardized Gompertz output: the latent state and normalized time pass through a single hidden layer of width 64 with SiLU activation, followed by a linear projection to the two size channels. Because the final linear layer's weights and bias are initialized to exact zeros, the decoder output at initialization is identically equal to the z-scored Gompertz curve; although the hidden layer is randomly initialized, it exerts zero influence until the output weights move during training. In the base configuration, this residual pathway was trainable from epoch 0 without gating. For the held-out target taxon in each fold, the gradient of its parameter row is zeroed throughout training, locking $r$ and $K$ at $\text{softplus}(0) \approx 0.693$ and $\lambda$ at 0.

### 3.5 Discrete Sequence Baseline

To benchmark continuous-time integration against standard discrete sequence modeling, we trained a two-layer Long Short-Term Memory (LSTM) network (hidden width 64) on identical data splits. The LSTM receives the exact same 5-dimensional standardized state vectors alongside explicit elapsed time intervals ($\Delta t_k = t_k - t_{k-1}$) as an auxiliary input channel. During training, the LSTM was optimized with teacher forcing over observed frames; at validation and test time, it generated multi-step trajectories autoregressively from the initial three-frame context window without access to ground-truth future observations.

### 3.6 Optimization and Training Protocol

All models (~484,000 trainable parameters for the gray-box NODE) were trained for 400 epochs using the Adam optimizer with batch size 32, gradient norm clipping at 1.0, and zero weight decay. The base learning rate was set to $5 \times 10^{-4}$, while the ODE saturation head was trained at $1 \times 10^{-4}$. To stabilize parameter convergence across irregular batches, we maintained an Exponential Moving Average (EMA) of model weights with decay rate 0.999.

The training objective combined a log-squared error on the two size channels ($\epsilon = 10^{-4}$), a masked MSE physiology term on greenness (weight 0.2), and an initial-state penalty $0.01 \|h(t_0)\|_2^2$ ← FIX. Although the decoder predicts tray-normalized centroid coordinates $(x, y)$, setting the position loss weight to zero means centroid error is never computed; those coordinates serve solely as encoded context inputs rather than optimization targets.

To prevent solver instability on long trajectories early in optimization, we applied a linear horizon curriculum: training loss was evaluated over the first 30% of post-context frames from epochs 0 to 100, expanding linearly to 100% of the trajectory by epoch 250. Model checkpoints were selected based on full-horizon validation MSE, discarding checkpoints prior to epoch 20 to prevent selection of under-trained initialization states. Across the five LOSO folds and five random seeds (0-4), we trained 25 independent model replicates.

## 4. Evaluation Protocol and Scorer Audit

### 4.1 Design Principle

The forecasting task defined in Section 2.6 requires predicting an individual plant's future canopy dimensions given only its own early observations. A valid evaluation of this task must satisfy two strict conditions:

- The prediction at any scored timestamp must depend on that plant's initial context and the learned model parameters.
- The integration grid must match that plant's actual observation timestamps.

Both conditions are violated by standard batched evaluation pipelined for latent ODEs (PROOF?), wherein variable-length trajectories are padded and integrated simultaneously along a shared temporal vector. Under a batched convention, the error assigned to an individual plant becomes a function of which other trajectories happen to share its mini-batch, turning the evaluation metric into an artifact of batch composition rather than a true per-plant forecast error. In this section, we define our accountable native-timestamp protocol (Section 4.2), detail the structural distortion introduced by shared-grid batching (Section 4.3), and quantify the resulting twofold accuracy inflation across our benchmark folds (Section 4.4).

### 4.2 Native-Timestamp Scoring

All headline results reported in this study use isolated per-track evaluation (batch size 1, deterministic ordering). For each held-out trajectory, the ODE solver receives strictly that plant's native timestamps (measured in hours since emergence). The normalized solver clock $\tilde{t}_k = (t_k - t_1) / (t_L - t_1) \in [0, 1]$, the adaptive Dormand-Prince (`dopri5`) integration knots, the context-encoder time features, and the neural residual pathway all operate exclusively on this plant-specific interval, while the species Gompertz curve is evaluated on the corresponding absolute hours. Because each trajectory is integrated independently, its score is strictly invariant to batch size and evaluation order.

The primary evaluation metric is canopy size MSE: the mean squared error between predicted and observed standardization side lengths $(\sigma_w, \sigma_h)$, averaged across both dimensions and over all valid frames of a trajectory. Within each leave-one-species-out (LOSO) fold, squared errors are pooled across all held-out trajectories to compute a seed-level score, and fold performance is reported as the unweighted mean across the five random seeds (0-4). Standardization parameters ($\mu, \sigma$) are derived exclusively from each fold's training trays.

To provide a comprehensive assessment of forecasting behavior, we compute a secondary metric suite on the same, native timestamps:

- **Post-Context Size MSE:** Squared error computed exclusively over future forecast frames ($k \ge 4$), excluding the three input context frames to isolate genuine extrapolation from input reconstruction.
- **Size MAE:** Mean absolute error across standardized canopy dimensions.
- **Seed Dispersion & Tail Behavior:** Five-seed minimum and maximum errors, median per-track MSE, and mean error across the five worst-performing trajectories per fold.
- **Ensemble Coverage:** The fraction of ground-truth size observations (across both width and height channels) falling within the empirical minimum-maximum envelope spanned by the five seed predictions.

An identical metric block is computed on the nine-species in-distribution test trays (Table 2) to contrast within-taxon generalization against cross-species transfer.

### 4.3 Shared-Grid Batching Convention

For comparison, we audited the standard batched evaluation path implemented in our training harness. In this convention, trajectories are loaded sequentially in mini-batches of 32. A collation routine pads shorter sequences to the maximum frame count $L_{\max}$ within the batch, zero-filling state vectors and extending timestamp vectors by repeating each plant's final observed timestamp. A single call to `odeint` then integrates the entire mini-batch simultaneously over the normalized clock of the longest trajectory in the batch (with ties broken by first appearance). Post-integration, padded tail entries are masked out so only each trajectory's true $L_i$ frames enter the loss calculation.

While computationally convenient, this shared-grid convention introduces three structural distortions for every trajectory shorter than the longest sequence in its batch ($L_i < L_{\max}$):

- **Context Clock Mismatch:** The plant's three context frames are encoded alongside the initial normalized timestamps of the longest batch track rather than its own fractional lifespan.
- **Latent Trajectory Misalignment:** Frame $k$ is evaluated at the longest track's normalized timestamp $\tilde{t}_{k,\text{longest}}$ rather than the plant's own relative developmental stage $\tilde{t}_{k,i}$.
- **Residual Phase Shift:** The neural residual pathway $r_{\text{res}}(h, \tilde{t})$ is queried at shared batch times rather than native plant times. (Only the species-level Gompertz baseline remains uncorrupted, as timestamp padding leaves a trajectory's valid absolute hours intact.)

Consequently, only the longest trajectory in each mini-batch is evaluated on its true biological clock; the distortion experienced by all remaining tracks depends arbitrarily on batch grouping and data-loader ordering. While batch-size sensitivity in deep learning is typically attributed to minor floating-point non-determinism (often affecting metrics below the third decimal place), the artifact documented here alters the mathematical estimand itself.

### 4.4 Quantifying the Evaluation Distortion

Table 3 contrasts held-out canopy size MSE across all five LOSO folds under both evaluation protocols, applied to the exact same 25 trained model checkpoints.

**Table 3.** Pooled held-out canopy size MSE under native-timestamp versus shared-grid evaluation across the five LOSO folds, alongside the error inflation ratio ($\text{MSE}_{\text{native}} / \text{MSE}_{\text{shared}}$).

| Fold | Held-Out Taxon | Native Timestamps (Accountable) | Shared Grid (Batched) | Inflation Factor |
|---:|---|---:|---:|---:|
| 1 | *Artemisia vulgaris* (ARTVU) | 0.8849 | 0.4308 | 2.05x |
| 2 | *Galium aparine* (GALAP) | 0.9993 | 0.4955 | 2.02x |
| 3 | *Chenopodium album* (CHEAL) | 1.4829 | 0.6699 | 2.21x |
| 4 | *Stellaria media* (STEME) | 0.6482 | 0.3265 | 1.99x |
| 5 | *Alopecurus myosuroides* (ALOMY) | 1.2006 | 1.1850 | 1.01x |

Across four of the five held-out species (ARTVU, GALAP, CHEAL, STEME), shared-grid batching artificially reduces apparent forecast error by roughly half, inflating headline accuracy by 1.99x to 2.21x. Notably, ALOMY exhibits virtually no distortion (1.01x), consistent with its trajectories frequently serving as the longest sequences within their respective mini-batches and thus executing on their native clocks under both protocols.

Two non-exclusive mechanisms account for this substantial error suppression on shorter tracks. First, evaluating a shorter trajectory on a longer track's unit interval compresses its effective integration horizon, damping divergent latent and residual fluctuations toward the smooth species Gompertz curve. Second, because the training harness utilized the same longest-track batch indexing, shared-grid evaluation replays the exact temporal compression seen during optimization, flattering the model when evaluated on held-out species. Regardless of which mechanism dominates, a benchmark metric that varies with mini-batch composition is scientifically invalid for single-plant forecasting. All subsequent results in Section 5 are therefore reported strictly under native-timestamp scoring.

### 4.5 Artifact Regeneration and Reproducibility

Because the legacy batched evaluation logs did not record post-context forecast errors or seed-level coverage envelopes, the complete benchmark artifact suite was regenerated from the saved checkpoints under the native-timestamp protocol (Section 4.2). The resulting per-fold evaluation tables capture the full metric block across both held-out species and in-distribution test partitions, alongside the learned six-parameter Gompertz rows for each taxon, ensuring full traceability for every empirical claim in Section 5.

## 5. Results

### 5.1 Forecasting Fidelity: Discrete vs. Continuous Models

We first evaluate whether the continuous-time latent ODE forecasts canopy expansion more accurately then discrete baselines under strict tray-disjoint data isolation. While continuous differential equation architectures were proposed specifically to handle non-uniformly sampled time series [rubanova2019], Table 4 reports held-out canopy size MSE across all five leave-one-species-out (LOSO) folds under our accountable native-timestamp protocols (Section 4.2).

**Table 4.** Held-out canopy size MSE across LOSO folds under native-timestamp evaluation. *All* denotes MSE averages across the complete trajectory; *Post* excludes the initial three context frames ($k \ge 4$) to isolate genuine extrapolation from input reconstruction. Because the LSTM and persistence baselines condition directly on observed initial frames, their context-window error is zero by construction. Lowest error per fold and evaluation window is shown in bold.

| Fold | Held-Out Taxon | Latent ODE (All) | Latent ODE (Post) | Discrete LSTM (All) | Discrete LSTM (Post) | Persistence (All) | Persistence (Post) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | *Artemisia vulgaris* (ARTVU) | 0.8849 | 0.9358 | **0.3021** | **0.3196** | 0.9816 | 1.0384 |
| 2 | *Gallium aparine* (GALAP) | 0.9993 | 1.1217 | **0.3817** | **0.4294** | 1.4933 | 1.6800 |
| 3 | *Chenopodium album* (CHEAL) | 1.4829 | 1.6365 | **0.1638** | **0.1810** | 0.7647 | 0.8448 |
| 4 | *Stellaria media* (STEME) | 0.6482 | 0.7022 | **0.2127** | **0.2307** | 1.2441 | 1.3494 |
| 5 | *Alopecurus myosuroides* (ALOMY) | 1.2006 | 1.3284 | **1.1831** | **1.3101** | 3.0320 | 3.3573 |

Across all five held-out species and under both evaluation windows, the discrete LSTM achieves lower forecasting error than the continuous latent ODE. Excluding the three context frames preserves this exact ranking across every fold, confirming that the LSTM's advantage reflects superior trajectory extrapolation rather than trivial input memorization. At the same time, the latent oDE outperforms the naive persistence baseline (repeating the final observed bounding-box dimensions) on four of five folds—most notably *Alopecurus myosuroides* (ALOMY, 1.2006 vs. 3.0320)—demonstrating the the continuous model captures substantive vegetative growth dynamics even where it trails the recurrent baseline.

Three empirical patterns sharpen this primary finding:

- **Magnitude of the Eudicot Gap:** Across the four broadleaf euricot holdouts (ARTVU, GALAP, CHEAL, STEME), discrete LSTM errors are roughly one-third to one-ninth the magnitude of the latent ODE errors (0.1638-0.3817 vs. 0.6482-1.4829).
- **Monocot Grass Convergence:** On ALOMY—the sole monocot grass holdout—both models exhibit elevated absolute errors and reach near-parity (1.1831 vs. 1.2006), indicating that narrow-leaved grass canopy geometry poses a shared forecasting challenge across both discrete and continuous paradigms.
- **Divergence from Prior Benchmarks:** Contrary to prior time-series benchmarks where continuous latent ODE's outperformed recurrent networks on irregular data [rubanova2019], our results demonstrate that under strict cross-species transfer without target-species training examples, unconstrained discrete gating generalizes substantially better than a strongly parameterized continuous gray-box model.

### 5.2 Mechanistic Diagnostic of the Forecasting Gap

To determine why the continuous gray-box model underperforms the discrete baseline on unseen species, we conducted two targeted diagnostic experiments examining the decoder's parametric capacity and how species identity enters the latent state.

#### 5.2.1 Decoder Capacity vs. Residual Bypass

First, we tested whether the Gompertz decoder possess the mathematical capacity to represent true vegetative growth, or whether end-to-end training fails to utilize that capacity. Across all 25 base checkpoints (5 folds x 5 seeds), we outperformed a counterfactual parameter substitution: we replaced the learned species-law rows with the offline non-linear least-squares Gompertz fits ($r, K, \lambda$) for the nine training species and zeroed the output layer of the residual MLP ($r_{\text{res}} = 0$), rendering the size channels identically equal to the standardized offline curves. Offline fits optimize the inflection time $t_{\text{inf}}$ directly and convert to the Zwietering lag via $\lambda_{\text{zw}} = t_{\text{inf}} - 1/r$, matching the decoder's parameterization (Section 3.4; e.g. AGRRE width has an inflection at 281.2 h and a recorded Zwietering lag of 77.2 h). We then scored the in-distribution validation trays under native-timestamp evaluation, verifying reproduction of the shared-grid control within $4 \times 10^{-8}$.

Under this substitution, native-timstamp validation size MSE decreased across all 25 seeds, yielding a mean error reduction of 0.230 (range: 0.094-0.355), with fold means of 0.235 (ARTVU), 0.310 (GALAP), 0.295 (CHEAL), 0.198 (STEME), and 0.111 (ALOMY). Because zeroing the residual leaves the deterministic standardized Gompertz curve, post-substitution error is identical across seeds within each fold; pre-substitution variance across seeds therefore localizes entirely within the learned neural components. By contrast, leaving the trained residual active yielded validation MSEs ranging from 1.361 to 1.600.

Two protocol conclusions follow from this diagnostic. First, the native-timestamp error reduction exceeds the shared-grid reduction (0.230 vs. 0.132) across four of five folds, confirming that the learned residual is partly tuned to the shared-clock artifacts under which it was trained; ALOMY is again the sole exception (0.111 native vs. 0.174 shared), consistent with its shared-grid invariance in Section 4.4. Second, the parametric decoder is provable capable of representing accurate biological growth curves, but standard end-to-end optimization fails to converge to that solution: despite being initialized to exact zeros, the residual pathway absorbs training dynamics that gradient descent prefers over updating the constrained Gompertz parameters—a failure mode we term residual bypass.

#### 5.2.2 Species Identity Lives in a Lookup Table Held-Out Taxa Cannot Train

The second mechanism concerns where taxonomic identity enters the architecture. Early-stage seedlings are optically ambiguous: top-down MFWD imagery—collected across multiple daily passes under varying lead angles—yields raw three-frame context vectors whose pairwise cosine similarity sits at 0.881-0.954 for held-out tracks and approximately 0.865 on the nine-species validation trays. Rather than collapsing these inputs, the feedforward context encoder actively separates them: pre-embedding encoder outputs exhibit mean pairwise cosine similarities of 0.753-0.861 on held-out tracks and 0.631-0.737on validation tracks (Table 6), increasing angular separation by roughly 0.15-0.25 cosine units relative to raw inputs.

**Table 6.** Seed-mean pairwise cosine similarity of latent context representations across stages and taxonomic pair types. Raw 18-dimensional standardized inputs (seed-independent) exhibit cosine similarities of 0.881-0.954 on held-out tracks and 0.865 across validation trays.

| Fold | Held-Out Taxon | Held-Out (Pre-Embed) | Val-9 All (Pre-Embed) | Val-9 Same-Species (Pre) | Val-9 Cross-Species (Pre) | Val-9 Same-Species (Post) | Val-9 Cross-Species (Post) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | *Artemisia vulgaris* (ARTVU) | 0.861 | 0.631 | 0.710 | 0.621 | 0.744 | 0.465 |
| 2 | *Galium aparine* (GALAP) | 0.783 | 0.678 | 0.760 | 0.668 | 0.793 | 0.500 |
| 3 | *Chenopodium album* (CHEAL) | 0.850 | 0.737 | 0.799 | 0.730 | 0.831 | 0.521 |
| 4 | *Stellaria media* (STEME) | 0.753 | 0.670 | 0.754 | 0.660 | 0.785 | 0.495 |
| 5 | *Alopecurus myosuroides* (ALOMY) | 0.759 | 0.697 | 0.777 | 0.687 | 0.802 | 0.505 |

Taxonomic discrimination, however, is delegated almost entirely to the species-embedding table added after the encoder. On validation trays, same-species pairs sit only 0.09 cosine units above cross-species pairs prior to embedding addition (0.710-0.799 vs. 0.621-0.730); after adding the projected species embedding $W_{\text{spec}}$, same-species cosine similarity rises to 0.744-0.831 while cross-species similarity drops to 0.465-0.521. Because the held-out species' embedding row is frozen at random initialization with zeroed gradients during LOSO training to prevent leakage, its post-embedding state carries no informed taxonomic signal beyond what can be inferred from three early seedling frames. The zero-shot gap in Section 5.1 thus arises from two compounding factors: species knowledge concentrated in a lookup table that transfer evaluation deliberately disables, paired with a decoder whose residual pathway absorbs training-set dynamics that do not generalize across taxa.

### 5.3 Utility of Continuous-Time Structure

Although the continuous formulation incurs a point-accuracy penalty relative to a discrete LSTM on cold cross-species transfer, its explicit biological parameterization provides three structural capabilities unavailable in black-box sequence models.

#### 5.3.1 Biological Parameter Anchoring Stabilizes In-Distribution Training

Initializing the nine in-distribution species' Gompertz rows at their offline-fitted values rather than neutral defaults (while keeping the held-out species locked at zero initialization) lowered native-timestamp size MSE on the nine-species test trays across every fold: from 0.815 to 0.502 (ARTVU fold), 0.817 to 0.433 (GALAP), 0.860 to 0.453 (CHEAL), 0.645 to 0.436 (STEME), and 0.572 to 0.386 (ALOMY)—representing error reductions of 0.19 to 0.41 MSE units (32% to 47%). Starting the mechanistic heads near true biological values prevents the neural residual from dominating early optimization, consistent with the counterfactual findings in Section 5.2.1.

On held-out target species, however, offline anchoring yielded mixed transfer effects: forecast error improved substantially on *Artemisia vulgaris* (-0.230) and *Chenopodium album* (-1.004), remained virtually unchanged on *Galium aparine* (+0.003), and degraded on *Stellaria media* (+1.291). Biological anchoring therefore acts as a reliable in-distribution stabilizer, but cannot guarantee zero-shot generalization when an unseen taxon's growth kinetics diverge from the training cohort.

#### 5.3.2 Lightweight 20-epoch Adaptation to Novel Taxa

The primary operational advantage of exposing explicit biological parameters lies in low-cost species onboarding. Loading each trained base checkpoint and fine-tuning only the six scalar Gompertz parameters ($r, K, \lambda$ for width and height) of the held-out species for 20 epochs—with all encoder, ODE vector field, decoder, and residual weights frozen—imrpoved native-timstamp test error across all five relative to the cold model (Table 7).

**Table 7.** Few-shot adaptation on held-out species' test trays (15% split isolated from adaptation optimization) before (Cold) and after (Adapted) 20 epochs of fine-tuning solely the six taxon-level Gompertz parameters, alongside mean error change ($\Delta$MSE) and replicate win rate across five random seeds.

| Fold | Held-Out Taxon | Cold Base MSE | Adapted MSE (20 Ep.) | $\Delta$MSE | Seeds Imrpoved |
|---:|---|---:|---:|---:|---:|
| 1 | *Artemisia vulgaris* (ARTVU) | 0.6586 | 0.6095 | -0.0491 | 5/5 |
| 2 | *Galium aparine* (GALAP) | 1.2516 | 1.1249 | -0.1267 | 5/5 |
| 3 | *Chenopodium album* (CHEAL) | 1.2150 | 1.0958 | -0.1192 | 5/5 |
| 4 | *Stellaria media* (STEME) | 0.8407 | 0.7882 | -0.0525 | 5/5 |
| 5 | *Alopecurus myosuroides* (ALOMY) | 1.2370 | 1.2362 | -0.0008 | 2/5 |

Four of five folds—every broadleaf eudicot species—improved across all 5/5 random seeds (reduction of 0.049 to 0.127 MSE). On the grass holdout (ALOMY), the mean gain was negligible (-0.0008, improving on 2/5 seeds), reinforcing that monocot leaf architecture diverges structurally from the predominantly broadleaf dynamics learned during training. Adjusting just six interpretable scalars against a frozen dynamics engine requires a tiny fraction of full retraining compute and provides a direct, low-dimensional adaptation interface—alongside the ability to execute in silico physiological interventions (such as manually lowering $r$ or $K$ to simulate herbicide suppression or resource ceilings)—that black-box recurrent baselines lack.

### 5.4 Summary of Empirical Findings

Across five LOSO folds, the discrete LSTM outperforms the continuous gray-box latent ODE in raw point accuracy despite the continuous gray-box latent ODE in raw point accuracy despite the ODE's native handling of irregular timestamps. Counterfactual diagnostics demonstrate that this gap stems from two compounding mechanisms: reliance on a species-embedding table that cannot be trained for held-out taxa, and end-to-end training dynamics that route around the biologically constrained Gompertz heads via residual bypass even though the decoder can express true growth curves when given offline fits. In exchange, the continuous formulation provides explicit physiological parameters, consistent in-distribution gains from biological anchoring, and rapid 20-epoch adaptation to novel broadleaf taxa. Section 6 discusses how trade-offs should guide model selection in operational digital agriculture.

## 6. Discussion

### 6.1 Principal Findings

This study addressed two foundational questions in agricultural time-series modeling: whether a continuous-time latent ODE forecasts plant canopy expansion more accurately than a discrete sequence baseline under strict data isolation, and whether its biologically parameterized structure recovers transferable plant physiology. The answer to the first question is negative. Across five leave-one-out-species (LOSO) folds, a discrete LSTM trained on identical tray-disjoint splits achieved lower forecasting error on every held-out species, and this advantage persisted when initial context frames were excluded from scoring.

The answer to the second question reveals a structural trade-off. Counterfactual substitution proved that the model's Gompertz decoder possesses the mathematical capacity to represent biologically accurate growth curves, and anchoring species parameters to offline fits consistently improved in-distribution accuracy while enabling rapid, twenty-epoch adaptation on four of five unseen taxa. However, standard end-to-end training did not converge toward those biological parameters autonomously: an unconstrained neural residual pathway—despite being initialized to zero—absorbed the training dynamics instead, while taxonomic identity remained isolated in a species-embedding lookup table that LOSO evaluation renders untrainable. Finally, our benchmark audit demonstrated that standard batched ODE evaluation across a shared temporal grid inflated headline accuracy roughly twofold on four of five folds, an evaluation artifact invisible unless each trajectory is scored on its native timestamps.

### 6.2 Why Discrete Models Outperform Gray-Box NODEs Under Distribution Shift

Our empirical ranking contrasts with early neural ODE benchmarks, where continuous-time models outperformed discrete recurrent networks on irregularly sampled series [rubanova2019]. Two characteristics of our phenotyping setting explain this reversal. First, classical irregular time-series benchmarks typically evaluate interpolation or extrapolation within a seen distribution, whereas LOSO cross-validation tests zero-shot transfer to an unseen taxon—a regime where the inductive bias of a learned continuous vector field offers limited leverage without prior taxonomic conditioning. Second, out architecture imposes a strong parametric constraint in the decoder that creates an optimization tensions during end-to-end training.

The residual-bypass diagnostic (Section 5.2.1) demonstrates that when a constrained mechanistic head and an unconstrained neural pathway compete to minimize the same reconstruction loss, gradient descent favors the unconstrained pathway—even when the parametric equation is fully capable of expressing the ground-truth trajectory. This behavior aligns with observations in hybrid scientific machine learning across other domains, where neural residual terms tend to dominate mechanistic components unless explicitly regularized [CITE: hybrid UDE/gray-box modeling paper, e.g. Rackauckas et al. 2020]. For plant phenotyping the practical implication is clear: a biologically parameterized decoder is not self-enforcing. Without architectural safeguards—such as residual gating, stages optimization, or offline parameter anchoring—unconstrained neural pathways will override the interpretable growth laws.

### 6.3 Where Taxonomic Knowledge Should Live

Our encoder diagnostic overturned the initial hypothesis of context-encoder collapse (Section 5.2.2). Rather than collapsing early seedling observation to a single point, the feedforward encoder actively increased angular separation among individual trajectories relative to raw optical inputs. Instead, the zero-shot bottleneck arose because almost all taxonomic discrimination was delegated to the post-encoder species-embedding table. Under LOSO evaluation, the held-out species' embedding row remains frozen at random initialization, leaving the dynamics engine with no taxonomic prior beyond what three optically similar seedling frames provide.

This findings points to an actionable architectural principle for cross-species phenotyping: taxonomic knowledge stored exclusively in discrete lookup tables cannot transfer to novel taxa. Future continuous-time phenotyping models should distribute species-level inductive biases across shared, observable features—such as conditioning dynamics on morphometric ratios, leaf-shape descriptors, hierarchical phylogenetic embeddings, or auxiliary physiological traits—that remain active and informative encountering uncalibrated species at test time.

### 6.4 The *Alopecurus myosuroides* (ALOMY) Anomaly

Across every stage of our evaluation, the sole monocot grass holdout, *Alopecurus myosuroides* (ALOMY), exhibited distinct behavior compared to the four broadleaf eudicot holdouts: it was the only fold whose shared-grid and native-timestamp errors coincided (1.01x), the only fold where the discrete LSTM and latent ODE reached near-parity, the fold with the smallest gain from offline parameter substitution, and the only taxon where twenty-epoch parameter adaptation failed to improve across most random seeds.

Loader diagnostics confirm that this pattern is not caused by ALOMY tracks setting the batch clock, as its sequences are comparatively short and rarely represent the longest trajectory in a mini-batch. While our current experiments do not isolate a single causal factor, two botanical explanations warrant investigation, first, the erect, narrow-leaved architecture of grass seedlings produce high aspect-ratio bounding boxes whose planar projections behave differently from rosette-forming broadleaf audicots; second, earlier developmental truncation in graded trays may curtail the asymptotic plateau phase that sigmoidal Gompertz curves are designed to model. Documenting this consistent exception across four independent diagnostics provides an important benchmark reference for future multi-lineage phenotyping studies.

### 6.5 Evaluation Integrity in Continuous-Time Phenotyping

The shared-grid evaluation artifact documented in Section 4 carries methodological implications beyond this study. Padding variable-length trajectories and integrating them simultaneously along the longest track's normalized clock is standard engineering pattern for batched ODE solvers. However, under that convention, a plant's forecast error depends arbitrarily on which other trajectories share its min-batch—transforming the evaluation metric into an artifact of batch composition rather than a true single-plant forecast error.

The twofold accuracy inflation observed across four of five folds lies orders of magnitude beyond floating-point non-determinism, and out native-timestamp confirmed that the learned neural residual had partially adapted to the shared-clock compression seen during training. We therefore recommend that continuous-time benchmarks on irregular phenotyping data adopt isolated, per-track integration on native observation timestamps as the mandatory evaluation standard.

### 6.6 Limitations

Several methodological boundaries frame the interpretation of our results:

- **Canopy Proxy vs. Biomass:** Our forecasting target consists of top-down bounding-box side lengths $(\sigma_w, \sigma_h)$, which measure planar canopy extent rather than volumetric biomass or leaf area index, and lacks physical metric calibration ($\text{cm}^2$).
- **Single-Facility Scope:** All trajectories originate from a single automated greenhouse facility collected between June and December 2021; generalization across field environments, illumination regimes, and sensor platforms remains untested.
- **Context Window & Baseline Breadth:** Input context was fixed to the initial three frames, and continuous models were compared against a single recurrent architecture (LSTM). Alternative formulation—such as Neural Controlled Differential Equations (CDEs), ODE-RNN encoders, or attention-based sequence models—were not evaluated under this protocol.
- **Diagnostic vs. Deployable Training:** Our offline parameter substitution established decoder representational capacity rather than a standalone zero-shot training algorithm.

### 6.7 Conclusion

Continuous-time gray-box latent ODEs trade raw point-forecasting accuracy for structural capabilities valuable to quantitative plant science: physiological parameters ($r, K, \lambda$) that agronomists can interpret, in silico interventions that simulate stress or resource limits, and lightweight species onboarding requiring only twenty epochs of fine-tuning on six scalar parameters per channel. Whether this trade-off is advantageous depends directly on the operational objective. When maximum predictive accuracy on seen or closely related distributions is paramount, discrete sequence models remain superior in choice. Conversely, when scientific interpretability, counterfactual scenario simulation, and rapid adaptation to novel broadleaf taxa are required, continuous-time formulations offer a compelling framework—provided their mechanistic parameter heads are safeguarded against residual bypass and evaluated strictly on each plant's native biological clock.
