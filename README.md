# Function-space variational inference for gravitational-wave population fields, with Monte Carlo uncertainty marginalized

**Status: design notes (2026-12-12).** Nothing here has been implemented or tested yet. Derivations marked
*(to check)* are ours and still need independent checking. The literature summary in [§2](#2-what-the-literature-says)
comes from a deep-research run whose claims were each checked by three independent verifiers. The sections on
information field theory and the Essick et al. metric were added afterwards and did not go through that check.

---

## Contents

1. [Problem](#1-problem)
2. [What the literature says](#2-what-the-literature-says)
3. [Setup and notation](#3-setup-and-notation)
4. [The likelihood metric](#4-the-likelihood-metric)
5. [MGVI with the event metric](#5-mgvi-with-the-event-metric)
6. [The infinite-dimensional limit: a grid-free form](#6-the-infinite-dimensional-limit-a-grid-free-form)
7. [Marginalizing over the Monte Carlo uncertainty](#7-marginalizing-over-the-monte-carlo-uncertainty)
8. [Hyperparameters](#8-hyperparameters)
9. [Algorithm](#9-algorithm)
10. [Cost and scaling](#10-cost-and-scaling)
11. [Validation plan](#11-validation-plan)
12. [Toward nonstationary priors](#12-toward-nonstationary-priors)
13. [Caveats and open questions](#13-caveats-and-open-questions)
14. [References](#14-references)

---

## 1. Problem

Weakly modelled population analyses of binary black holes, such as PixelPop
([Heinzel et al. 2024a](https://arxiv.org/abs/2406.16813), [2024b](https://arxiv.org/abs/2406.16844);
[Alvarez-Lopez et al. 2025](https://arxiv.org/abs/2506.20731)), describe the merger rate density as a log-rate field
$\phi(\theta)$ over source parameters $\theta$, for example $(\ln m_1, q)$ or $(\ln m_1, q, \chi_{\rm eff}, \chi_p, z)$.
The field has a Gaussian-process prior, usually Matérn / SPDE, controlled by a few hyperparameters (amplitude,
smoothness $\nu$, length scales). In practice the field lives on a grid, typically $100 \times 100$ in 2D, and is
written in the prior's whitened eigenbasis $w \sim \mathcal N(0, I)$:

$$\phi = \sum_k a_k(\vartheta)\, w_k\, v_k ,$$

where $v_k$ are the prior eigenmodes and $a_k(\vartheta)$ their amplitudes. The likelihood is the selection-corrected
inhomogeneous Poisson-process likelihood. Its integrals are estimated by Monte Carlo sums over each event's
parameter-estimation (PE) samples and over found injections.

NUTS works, but it is expensive. It scales badly with the number of modes, and some chains freeze in warm-up. In
the whitened coordinates the posterior is close to Gaussian. **Goal:** a variational method that

* is well-posed for the field itself, i.e. in the limit of infinite resolution, and not only for one grid;
* scales to $10^4$–$10^8$ modes and to fields of 4 to 7 or more dimensions;
* handles the hyperparameters;
* **propagates the Monte Carlo uncertainty of the likelihood estimator into the posterior**, instead of reporting it
  separately ([Heinzel et al. 2025](https://arxiv.org/abs/2509.07221)) or enforcing it with cuts on $N_{\rm eff}$ or
  ${\rm Var}\ln\hat{\mathcal L}$ ([Essick & Farr 2022](https://arxiv.org/abs/2204.00461);
  [Talbot & Golomb 2023](https://arxiv.org/abs/2304.06138)).

The proposal: **metric Gaussian variational inference (MGVI) using the event metric of the Poisson likelihood.** This
metric has rank at most the number of events, and its exact form is known. The Monte Carlo noise of the estimator
enters as a second operator of the same kind, built from the same samples. Both operators have closed forms that do
not depend on the discretization.

---

## 2. What the literature says

### 2.1 Which Gaussian guides make sense in infinite dimensions (verified)

Take a Gaussian prior $\mu_0 = \mathcal N(0, C_0)$ on a separable Hilbert space and a posterior with a density with
respect to it. The reverse KL divergence $D_{\rm KL}(\nu \,\|\, \mu)$ from a Gaussian guide $\nu$ to the posterior is
finite only if $\nu$ is *equivalent* to $\mu_0$. Otherwise the two are mutually singular and the ELBO is $-\infty$.
By the Feldman–Hájek theorem, equivalence needs two things
([Pinski, Simpson, Stuart & Weber 2015a](https://arxiv.org/abs/1310.7845),
[2015b](https://arxiv.org/abs/1408.1920)):

* **mean:** the mean shift lies in the Cameron–Martin space. In whitened coordinates, its mode coefficients are
  square-summable;
* **precision:** the precision is $C_0^{-1} + \Gamma$ with $C_0^{1/2}\Gamma C_0^{1/2}$ Hilbert–Schmidt and the
  quadratic form strictly positive. In whitened coordinates, the guide precision is $I + \Gamma_w$ with
  $\sum \lambda_i(\Gamma_w)^2 < \infty$.

Consequences:

* **Admissible guides.** Several concrete families are admissible
  ([Pinski et al. 2015b](https://arxiv.org/abs/1408.1920)):
  * identity plus a low-rank update in whitened coordinates;
  * a dense $K \times K$ block on the leading prior modes, with the prior kept on the rest (a minimizer exists);
  * a diagonal guide, only if its high modes revert to $\mathcal N(0,1)$.
* **Truncation is singular.** Truncating to $K$ modes with zero variance above them gives a singular guide.
* **Learned precision operators need regularizing.** Without a smoothness penalty or taper, minimizing sequences can
  oscillate at ever higher frequency ([Pinski et al. 2015a](https://arxiv.org/abs/1310.7845), Thm 3.10).
* **No BNN-style function-space VI.** A finite-dimensional guide pushed through a map, such as a BNN or a finite basis,
  and scored against a non-degenerate GP prior has KL $= \infty$ in both directions
  ([Burt et al. 2020](https://arxiv.org/abs/2011.09421)). Rescuing it means changing the divergence, for example to a
  regularized KL ([Wild, Hu & Sejdinovic 2022](https://arxiv.org/abs/2205.06342)).

### 2.2 Low-rank, likelihood-informed structure (verified)

* **Linear Gaussian problems.** With finite data, the posterior differs from the prior only on a finite-dimensional
  subspace, whose dimension is the rank of the data-misfit Hessian. The best rank-$r$ update comes from the leading
  eigenpairs $(\lambda_i, u_i)$ of the prior-preconditioned Hessian: precision $C_0^{-1}$ plus a rank-$r$ term with
  weights $\lambda_i/(1+\lambda_i)$. It is optimal for forward KL, reverse KL, Rényi divergences and Hellinger all at
  once ([Carere & Lie 2024](https://arxiv.org/abs/2411.01112), [2025](https://arxiv.org/abs/2503.24209)).
* **Nonlinear problems.** The prior-to-posterior update often sits in a low-dimensional likelihood-informed subspace
  (LIS), with the prior marginal kept on its complement ([Cui et al. 2014](https://arxiv.org/abs/1403.4680)). MCMC
  built on this split (DILI) mixes independently of the discretization
  ([Cui, Law & Marzouk 2016](https://arxiv.org/abs/1411.3688)).

### 2.3 Information field theory (not verified by the research run)

* **MGVI** ([Knollmüller & Enßlin 2019](https://arxiv.org/abs/1901.11033)) works in standardized coordinates.
  * The guide is $\mathcal N(\bar w, (I + M(\bar w))^{-1})$, where $M$ is the likelihood's Fisher metric.
  * Only the mean is optimized, by a sampled KL with antithetic pairs.
  * The covariance is never stored: samples come from conjugate-gradient solves.
  * It tends to underestimate widths somewhat.
* **geoVI** ([Frank, Leike & Enßlin 2021](https://arxiv.org/abs/2105.10470)) adds a nonlinear coordinate transform
  built from the same metric, for moderately non-Gaussian posteriors.
* **Correlated-field model.** IFT's correlated-field model puts the power-spectrum hyperparameters in standardized
  coordinates as well, and infers them jointly with the field.
* **Software:** NIFTy.re, a JAX implementation of NIFTy (Edenhofer et al. 2024).

**Where the pieces meet.** MGVI's covariance $(I + M)^{-1}$ is exactly an "identity plus likelihood-informed"
precision. If $M$ has finite rank or is trace class, the guide is admissible in the sense of §2.1. The rest of these
notes show that for the population likelihood, $M$ has rank at most the number of events, and that its form is
known exactly.

---

## 3. Setup and notation

* **Events and samples.** Events $e = 1, \dots, N$ (for example $N = 259$). Each event has PE samples $\theta_{es}$,
  $s = 1, \dots, M_e$, with weights $u_{es} \propto 1/\pi_{\rm PE}(\theta_{es})$ that divide out the PE prior.
* **Injections.** Found injections $\theta_j$, $j = 1, \dots$, with weights $v_j \propto 1/p_{\rm draw}(\theta_j)$,
  out of $T$ generated.
* **Field.** The log-rate field is $\phi$. Its population density is $p(\theta) \propto e^{\phi(\theta)}$ (on a grid,
  $\phi_k$ on bin $k$).
* **Monte Carlo estimators:**

$$\hat Z_e = \frac{1}{M_e}\sum_s u_{es}\, e^{\phi(\theta_{es})}, \qquad
  \hat\xi = \frac{1}{T}\sum_j v_j\, e^{\phi(\theta_j)} .$$

* **Rate-marginalized log-likelihood** (a scale-invariant prior on the rate):

$$\ln\hat{\mathcal L}(\phi) = \sum_e \ln\hat Z_e - N\ln\hat\xi .$$

  (The rate-explicit Poisson form $\sum_e\ln\hat Z_e - \hat N_{\rm exp}$ works the same way: see §4.)

* **Reweighted shares.** Let $p_e$ be the share of event $e$'s reweighted samples at each location, and $d$ the share
  of the detectable rate:

$$p_e(x) = \sum_s \tilde u_{es}\,\delta(x - \theta_{es}), \quad \tilde u_{es} = \frac{u_{es} e^{\phi(\theta_{es})}}{\sum_{s'} u_{es'} e^{\phi(\theta_{es'})}};
  \qquad d(x) = \sum_j \tilde v_j\, \delta(x - \theta_j), \quad \tilde v_j = \frac{v_j e^{\phi(\theta_j)}}{\sum_{j'} v_{j'} e^{\phi(\theta_{j'})}} .$$

  On a grid, $p_{ek}$ is the reweighted histogram of event $e$'s samples in bin $k$, and $d_k$ the same for the
  injections.

* **Whitening.** $\phi = J w$, with $J = C_0^{1/2}$ when the hyperparameters are fixed: on the grid,
  $J = V\,{\rm diag}(a)$.

**Key structural fact:** $\hat{\mathcal L}$ depends on $\phi$ only through its values at finitely many points: all
PE samples and all found injections, about $7\times10^6$ for GWTC-5 with 20000 samples per event. All of §4–§7 follows
from this.

---

## 4. The likelihood metric

### 4.1 Derivation *(to check)*

Differentiating with respect to $\phi$ (functional derivatives, or per bin on a grid):

$$\frac{\partial \ln\hat{\mathcal L}}{\partial\phi} = \sum_e p_e - N d ,$$

$$-\frac{\partial^2 \ln\hat{\mathcal L}}{\partial\phi\,\partial\phi^{\!\top}}
 = \underbrace{\sum_e p_e p_e^{\top} - N\, d d^{\top}}_{\text{outer products}}
 + \underbrace{{\rm diag}\!\Big(N d - \sum_e p_e\Big)}_{\text{vanishes at the fit}} .$$

Where the field reproduces the observed counts, $\sum_e p_e = N d$ (the stationarity condition of the likelihood in
$\phi$), the diagonal term vanishes. What remains is

$$\boxed{\;M_\phi = \sum_e (p_e - d)(p_e - d)^{\top}\;}$$

To see this, expand the right-hand side and use $\sum_e p_e = N d$. $M_\phi$ is positive semi-definite and has rank at
most $N - 1$. The missing direction is the constant shift of $\phi$: the rate-marginalized likelihood does not depend
on the overall normalization, and $M_\phi\mathbf 1 = 0$. In the rate-explicit Poisson form the result is
$M_\phi = \sum_e p_e p_e^\top$, of rank at most $N$, and the expected-count term fixes the normalization.

### 4.2 Relation to Essick et al. (2022)

This is the metric of [Essick, Farr, Fishbach, Holz & Katsavounidis (2022)](https://arxiv.org/abs/2207.05792),
Appendix A ("Perturbative Analysis for Small Anisotropies"), written for a log-rate field.

* **Their expansion.** They perturb the rate as $\mathcal R\,p(\theta)(1 + \eta(\theta))$. The selection term is then
  linear in $\eta$, so the second-order term comes only from the detected events:
  ${\rm Cov}^{-1}[\eta(\theta), \eta(\theta')] = \sum_i p(\theta \mid D_i)\, p(\theta' \mid D_i)$ (their Eq. A5).
* **Their eigendecomposition**, for the 63 O3 events:
  * only parameter-space regions supported by the base model are constrained;
  * the eigenvalues decay roughly exponentially, out to the 63rd.

  The rank is at most the number of events.
* **Caveat.** These notes are based on a summary of that appendix, extracted by a fetch tool. Check the equations
  against the paper.

### 4.3 In whitened coordinates

$$M_w = J^\top M_\phi J = G G^\top, \qquad G = [g_1, \dots, g_N], \qquad g_e = J^\top (p_e - d) .$$

Each $g_e$ is the gradient of $\ln\hat Z_e - \ln\hat\xi$ with respect to $w$. So $G$ is the $N$-column Jacobian of the
per-event log-likelihood terms: an empirical Fisher over events. It can be computed with one vmapped `jax.vjp`, or on
a grid as $N$ reweighted histograms followed by $N$ inverse transforms.

### 4.4 What the metric means

* **Intrinsic dimension.** It bounds the intrinsic dimension of the inference: at most $N$ directions in field space
  are informed by data. Every other direction is pinned to the prior, by construction.
* **Its column space is the LIS.** It is a data-driven, closed-form LIS that needs no MCMC draws and no gradient
  averaging.
* **Its eigenvalues measure information.** They say how strongly each direction is informed. In the LIS picture,
  $\lambda_i/(1+\lambda_i)$ is the fraction by which the variance shrinks.

---

## 5. MGVI with the event metric

### 5.1 The guide

At an expansion point $\bar w$, the guide is

$$q(w) = \mathcal N\!\big(\bar w,\; \Sigma\big), \qquad \Sigma = (I + G G^\top)^{-1} .$$

This is admissible (§2.1): $GG^\top$ has finite rank. It is the optimal low-rank structure of §2.2, with the Hessian
replaced by its positive semi-definite metric form.

### 5.2 Exact sampling with Woodbury

There is no conjugate gradient here; the result is exact for any number of modes $D$:

$$\Sigma v = v - G\,(I_N + G^\top G)^{-1} G^\top v ,$$

$$x = \Sigma\,(\xi + G\eta), \quad \xi \sim \mathcal N(0, I_D),\ \eta \sim \mathcal N(0, I_N)
 \;\Rightarrow\; x \sim \mathcal N(0, \Sigma).$$

Check: ${\rm Cov}(x) = \Sigma (I + GG^\top)\Sigma = \Sigma$. Each sample costs $O(DN)$ plus one $N\times N$ solve,
factorized once per $\bar w$ in $O(N^3)$, which is trivial for $N \sim 300$. Antithetic pairs $\pm x$ cancel the
odd-order noise, as in MGVI.

### 5.3 Mean update

With $\Sigma$ held fixed, minimize the sampled KL:

$$\bar w \leftarrow \arg\min_{m}\; \frac{1}{2S}\sum_{s=1}^{S}\sum_{\pm}\Big[-\ln\hat{\mathcal L}(m \pm x_s) + \tfrac12\|m \pm x_s\|^2\Big],$$

then recompute $G$ at the new $\bar w$ and repeat until the mean stops moving. The full Hessian of the
log-likelihood is never needed, only gradients.

### 5.4 Away from the fit

The diagonal term of §4.1 is dropped. That is exact only at the stationary point of the likelihood in $\phi$; with the
prior, the posterior mode is not exactly there. MGVI needs a positive semi-definite metric, which this is, and the
approximation affects only the guide covariance, not the objective. Alternatives to compare:

* the expected Fisher information of the Poisson process with measurement uncertainty;
* keeping the diagonal term wherever it is positive.

---

## 6. The infinite-dimensional limit: a grid-free form

Because $\hat{\mathcal L}$ depends on $\phi$ only through point evaluations (§3), everything can be written with the
prior kernel $k(x, y) = {\rm Cov}_0[\phi(x), \phi(y)]$, with no grid at all. Point evaluation is bounded on the
Cameron–Martin space (the RKHS of $k$), so each $g_e$ is a well-defined Cameron–Martin element. Its kernel
representer is a **kernel mean embedding** of the reweighted event posterior, minus that of the detectable
distribution:

$$\kappa_e(x) = \sum_s \tilde u_{es}\, k(x, \theta_{es}) - \sum_j \tilde v_j\, k(x, \theta_j) .$$

* **Woodbury core**, an $N \times N$ Gram matrix of embeddings in RKHS inner products (an MMD-type kernel matrix):

$$(G^\top G)_{ef} = \langle \kappa_e, \kappa_f\rangle_{\mathcal H}
 = \sum_{s,s'} \tilde u_{es}\tilde u_{fs'}\,k(\theta_{es}, \theta_{fs'}) - (\text{cross terms with } d) + (\text{the } d\text{--}d \text{ term}) .$$

* **Posterior covariance function** of the field under the guide:

$${\rm Cov}_q[\phi(x), \phi(y)] = k(x, y) - \kappa(x)^\top (I_N + G^\top G)^{-1} \kappa(y).$$

  This is GP regression with $N$ "pseudo-observations", each a linear functional of the field.
* **Exact at any resolution and in any number of dimensions.** Nothing refers to the grid or to the dimension of
  $\theta$. A 7D field over $(m_1, q, z, \chi_{\rm eff}, \chi_p, \dots)$ only needs the kernel evaluated in 7D,
  which Matérn kernels give in closed form. Well-posedness needs continuous prior samples (true for Matérn with
  $\nu > 0$) and a finite expected count $\int P_{\rm det}\, e^{\phi}$.

**Caveats for practice:**

* **The Gram matrix is expensive directly:** $N^2$ pairs times $M^2$ sample pairs, about $10^{13}$ kernel evaluations.
  Use random Fourier features, structured kernel interpolation (SKI / KISS-GP) or a mode basis. The answer then
  converges with resolution instead of being exact, which is the property needed: refining doesn't change the answer.
* **Random features, stationary or not.** With $R$ features $\varphi(x) \in \mathbb R^R$ and
  $k(x, y) \approx \varphi(x)^\top\varphi(y)$, each embedding collapses to one feature vector,
  $\kappa_e \leftrightarrow \Phi_e = \sum_s \tilde u_{es}\varphi(\theta_{es}) - \sum_j \tilde v_j\varphi(\theta_j)$.
  The Gram matrix becomes $\Phi^\top\Phi$ at cost $O(PR)$, and the field itself becomes $\phi = \varphi^\top \beta$ with
  $\beta \sim \mathcal N(0, I_R)$: a finite whitened basis with no grid, in any number of dimensions. Classical random
  Fourier features (Rahimi & Recht 2007) need a stationary kernel. The prior used in practice is not stationary: it is
  a Matérn field on a bounded domain with boundary conditions, from the eigenbasis of a graph Laplacian, and one may
  also want length scales that vary across parameter space, say finer at low mass where events are dense. Nonstationary
  Fourier features handle this. They sample frequency *pairs* from the spectral measure of a harmonizable kernel
  ([Ton, Flaxman, Sejdinovic & Bhatt 2018](https://arxiv.org/abs/1711.05615)), and regular (deterministic) Fourier
  features have been extended to harmonizable processes
  ([Jawaid, Karatas & Seewig 2026](https://arxiv.org/abs/2602.23006)). Deterministic features avoid the Monte Carlo
  error of random features, which would otherwise add to the estimator noise of §7.
* **The mean is the hard part.** By the representer theorem it lies in the span of $k(\cdot, \theta)$ over all
  $\sim 10^7$ points. The nonlinearity ($e^\phi$) means it must be found iteratively (§5.3), in a compressed
  representation: modes, inducing points or random features.

---

## 7. Marginalizing over the Monte Carlo uncertainty

### 7.1 The Monte Carlo noise as a random function

Write $\ln\hat{\mathcal L}(w) = \ln\mathcal L(w) + \varepsilon(w)$. The error $\varepsilon$ is a random function of
the field, with a realization fixed by the drawn PE samples and injections. Its covariance between field values is the
$C(\Lambda, \Lambda')$ of [Heinzel et al. 2025](https://arxiv.org/abs/2509.07221). What moves the posterior is the
**gradient** of the noise *(to check)*:

$$\nabla_\phi \varepsilon = \sum_e (\hat p_e - p_e) - N(\hat d - d) .$$

By the delta method for self-normalized importance sampling, ${\rm Var}\big(\sum_s \tilde u_s f_s\big) \approx
\sum_s \tilde u_s^2 (f_s - \bar f)^2$. Events are independent of each other and of the injections, so

$$\boxed{\;K_\phi = {\rm Cov}[\nabla_\phi\varepsilon]
 = \sum_e\sum_s \tilde u_{es}^2\,(\delta_{\theta_{es}} - p_e)(\delta_{\theta_{es}} - p_e)^{\top}
 + N^2\sum_j \tilde v_j^2\,(\delta_{\theta_j} - d)(\delta_{\theta_j} - d)^{\top}\;}$$

On a grid this becomes $\delta_\theta \to e_{k(\theta)}$, and with roughly uniform weights within an event,
$\sum_s \tilde u_{es}^2(\cdot) \approx N_{{\rm eff},e}^{-1}\,({\rm diag}\,p_e - p_e p_e^\top)$. That is multinomial
noise in how each event's samples spread over the field, plus a nearly diagonal injection term. In whitened
coordinates, $K_w = J^\top K_\phi J$. Its trace is finite: it is a finite sum of estimator variances, and point
evaluations are bounded on the Cameron–Martin space.

### 7.2 What it does to the posterior

To first order, the noise moves the Gaussian approximation's mean by one Newton step, $\delta\bar w = \Sigma\,\nabla_w
\varepsilon$, and leaves the covariance unchanged. The posterior we compute uses the realized estimator. The posterior
for the exact likelihood is therefore displaced from ours by an unknown shift with covariance $\Sigma K_w \Sigma$.
Marginalizing over that shift gives

$$\boxed{\;q_{\rm MC}(w) = \mathcal N\!\big(\bar w,\ \Sigma + \Sigma K_w \Sigma\big)\;}$$

* **Still valid in infinite dimensions.** Write $\Sigma + \Sigma K\Sigma = \Sigma^{1/2}(I + \Sigma^{1/2}K\Sigma^{1/2})
  \Sigma^{1/2}$. The middle factor is the identity plus a trace-class operator, so $q_{\rm MC}$ is equivalent to $q$,
  which is equivalent to the prior.
* **Grid-free form.** For the field itself, the extra covariance is

$${\rm Cov}_{\rm MC}[\phi(x), \phi(y)] = \sum_e\sum_s \tilde u_{es}^2\, r_{es}(x)\, r_{es}(y) + N^2 \sum_j \tilde v_j^2\, r_j(x)\, r_j(y),$$

$$r_{es}(x) = \Sigma(x, \theta_{es}) - \sum_{s'}\tilde u_{es'}\Sigma(x, \theta_{es'}), \qquad
  r_j(x) = \Sigma(x, \theta_j) - \sum_{j'}\tilde v_{j'}\Sigma(x, \theta_{j'}),$$

  where $\Sigma(x, y)$ is the guide's covariance function from §6.
* **Sampling is cheap: a Gaussian multiplier bootstrap.** Draw one standard normal per sample and per injection,
  $\zeta_{es}, \zeta_j \sim \mathcal N(0,1)$, and form the noisy histogram
  $\delta g = \sum_{e,s}\tilde u_{es}\zeta_{es}(\delta_{\theta_{es}} - p_e) - N\sum_j \tilde v_j \zeta_j(\delta_{\theta_j} - d)$.
  Then $\Sigma J^\top \delta g$ is an exact draw of the extra term, at the cost of one histogram and one
  Woodbury-preconditioned transform.

### 7.3 The bias term

Since $\mathbb E[\ln\hat Z] \approx \ln Z - \tfrac12{\rm Var}(\ln\hat Z)$, the log-likelihood estimator is biased. The
usual correction adds back $+\tfrac12\widehat{\rm Var}$ (Talbot & Golomb 2023; the "corrected likelihood"). Its
gradient enters the mean update of §5.3 directly, and the variance term has the same per-sample structure as $K$.

### 7.4 Why this helps

1. **Monte Carlo systematics for every quantity at once, inside the posterior.** For any linear quantity $f = a^\top
   w$, the extra variance $a^\top \Sigma K_w \Sigma a$ is exactly the first-order $\sigma_{\rm syst}^2$ of
   [Heinzel et al. 2025](https://arxiv.org/abs/2509.07221): ${\rm Cov}_{\rm post}(f, \varepsilon)$ for a Gaussian
   posterior is $a^\top\Sigma\nabla\varepsilon$. Credible intervals then include the Monte Carlo error, and no
   separate systematics run is needed.
2. **A principled replacement for $N_{\rm eff}$ and ${\rm Var}\ln\hat{\mathcal L}$ cuts.** Instead of discarding
   draws or events with poor Monte Carlo precision, the posterior widens exactly where few samples or injections set
   the field. One example: a low-mass, unequal-mass corner of parameter space where injections are sparse and a
   reported peak location is unusually sensitive to Monte Carlo noise ($\sigma_{\rm syst}/\sigma_{\rm stat} \approx
   0.4$ in one PixelPop analysis, against $\lesssim 0.1$ elsewhere).
3. **A diagnostic for where to spend compute.** Compare $K_w$ with the metric $GG^\top$, for example through the
   generalized eigenproblem $K_w u = \lambda\, GG^\top u$. Directions with large ratios are data-informed but limited
   by Monte Carlo noise. They show where more PE samples or injections would help, and could guide adaptive injection
   campaigns.
4. **Consistency with sample-based checks.** Rerunning with independent PE subsamples or injection subsets should give
   MGVI means spread as $\Sigma K_w\Sigma$. This is a direct empirical test (§11).

### 7.5 Limits

* **First order only.** It is good when $\sigma_{\rm syst} \ll \sigma_{\rm stat}$. At ratios of about 0.4–0.5, the
  higher-order terms, including noise in $G$ itself, start to matter.
* **Non-Gaussian noise.** $\varepsilon$ is only approximately Gaussian. Events with heavy-tailed weights (low
  $N_{\rm eff}$) break the delta method.
* **Evaluation point.** $K$ is evaluated at $\bar w$.
* **Interpretation.** $q_{\rm MC}$ is an average over Monte Carlo realizations: it gives intervals that cover across
  realizations. That is the right thing for reporting results, but it is not the posterior for the realized estimator.

---

## 8. Hyperparameters

* **Gaussian measures with different smoothness or length scale are generally mutually singular** in infinite
  dimensions. Inferring the hyperparameters $\vartheta$ jointly with a centred field is therefore ill-posed in the
  limit. The non-centred (whitened) parameterization avoids this: $w \sim \mathcal N(0, I)$ does not depend on
  $\vartheta$.
* **Options, in increasing order of ambition:**
  1. **Empirical Bayes.** Fix $\vartheta$ at its posterior median or mode from MCMC, or optimize it on the MGVI
     objective.
  2. **IFT-style joint MGVI.** Standardize $\vartheta$ as well, then pull the metric back through the full Jacobian
     $J = \partial\phi/\partial(w, \vartheta)$. The few $\vartheta$ columns add a few rows and columns to the Woodbury
     core. This is how NIFTy's correlated-field model infers spectra jointly with fields.
  3. **Small hyperparameter guide.** Use a normalizing flow on the few dimensions of $\vartheta$, conditioned on
     nothing, with the field guide's $\bar w(\vartheta)$ and $G(\vartheta)$ recomputed per draw (amortized or
     cached).
* **Open:** whether the $\vartheta$ directions (especially smoothness $\nu$) are well-behaved inside $J$, and how
  much $\vartheta$–field coupling matters for the reported quantities.

---

## 9. Algorithm

```
input: PE samples {θ_es, u_es}, found injections {θ_j, v_j}, T; prior (kernel / modes, hyperparameters ϑ)
init:  w̄ = 0 (prior mean), or a short MAP optimization

repeat until w̄ converges:
    1. at w̄: reweighted shares p_e, d          # histograms (grid) or weights (grid-free)
    2. G = [J^T (p_e - d)]_e                    # N columns; one vmapped VJP
    3. factorize  I_N + G^T G                   # N x N Cholesky
    4. draw S antithetic pairs x ~ N(0, Σ)      # Woodbury, §5.2
    5. w̄ ← argmin sampled KL (§5.3)            # Adam / L-BFGS, a few hundred steps
output: q = N(w̄, Σ)

MC marginalization (§7):
    6. K-draws: Gaussian multiplier bootstrap on samples and injections → Σ J^T δg
    7. q_MC = N(w̄, Σ + Σ K Σ);   report quantities from draws of q_MC
diagnostics:
    8. eigen-spectrum of G^T G (information), generalized eigenproblem K vs GG^T (MC-limited directions)
```

---

## 10. Cost and scaling

| Step | Grid (D modes) | Grid-free (P points, R features) |
|---|---|---|
| Shares $p_e, d$ | $O(P)$ histogram | $O(P)$ weights |
| $G$ | $N$ inverse transforms, $O(N D \log D)$ | $O(N P R)$ with random features |
| Woodbury core | $O(N^2 D + N^3)$ | $O(N^2 R + N^3)$ |
| One sample from $q$ | $O(N D)$ | $O(N R)$ |
| One $K$-draw | $O(P) + O(N D)$ | $O(P R)$ |

Here $N \approx 300$ events and $P \approx 7\times10^6$ points (PE samples plus injections). Grid modes range from
$D = 10^4$ (2D) to $10^8$ (4D at 100 per axis). Memory is dominated by $G$: $N \times D$ floats, which is 120 GB at
$D = 10^8$ in float32. At that size, keep $G$ implicit (recompute VJPs) or use features. One likelihood gradient costs
the same as in the current NUTS runs, about 10–25 ms on an A100 for 2D. MGVI needs roughly $10^3$–$10^4$ gradients
in total, against $\sim 10^6$ for long NUTS chains with tree depth 7.

---

## 11. Validation plan

1. **The Monte Carlo term first, which is cheap and decisive.** On an existing 2D run, compare
   $\mathrm{diag}(\Sigma K\Sigma)$, mapped to $\ln p(m_1, q)$, with the $\sigma_{\rm syst}$ maps from the sample-based
   method of [Heinzel et al. 2025](https://arxiv.org/abs/2509.07221). Use $\Sigma$ from the MCMC draws first, then
   from MGVI.
2. **MGVI against NUTS.** With the hyperparameters fixed at their posterior medians, compare:
   * held-out log density of the NUTS draws under $q$;
   * reported quantities: peak locations from local fits, $\chi_{\rm eff}$ widths by mass ratio, and their credible
     intervals;
   * the eigenspectrum of $GG^\top$ against the gradient-based LIS of the draws (principal angles).
3. **Discretization invariance.** Refine the grid from 50 to 100 to 200 per axis, and later grid-free. The posterior
   of smooth functionals should stay put.
4. **Monte Carlo resampling.** Rerun MGVI with independent PE subsamples and injection subsets. The spread of the
   means should match $\Sigma K\Sigma$ (§7.4, item 4).
5. **Hyperparameters jointly** (§8, options 2 and 3), then **geoVI** for the skewed directions.
6. **Higher-dimensional fields:** 4D $(m_1, q, \chi_{\rm eff}, \chi_p)$, then adding $z$, grid-free.

---

## 12. Toward nonstationary priors

The eventual goal is a nonstationary prior. The binary black hole population has structure on very different scales:
narrow peaks at low mass, where events are dense, and broad features at high mass. A single length scale over the
whole space is a compromise. A stationary prior either over-smooths the narrow features or lets noise through
elsewhere. The boundary-condition eigenbasis used now is already mildly nonstationary near the edges of the domain.

**What carries over unchanged.** The event metric (§4) and the Monte Carlo covariance (§7) depend only on the
likelihood: on point evaluations of $\phi$ at the samples and injections. The prior enters only through $J$ (or the
kernel $k$). So the method's core, $G = J^\top(p_e - d)$, the Woodbury structure, the $\Sigma K \Sigma$
marginalization and the grid-free embeddings, is prior-agnostic. Making the prior nonstationary changes only how
$J$, or $k$, is built and applied.

**Ways to build the prior, roughly in increasing order of flexibility:**

1. **Input warping.** Take a kernel that is stationary in warped coordinates $g(\theta)$, for example finer
   resolution at low $m_1$. Using $\ln m_1$ is already a fixed warp. A learned monotone warp adds a few
   hyperparameters and keeps every stationary tool, including classical random Fourier features in $g$-space.
2. **Nonstationary Fourier features** for harmonizable kernels: random frequency pairs
   ([Ton et al. 2018](https://arxiv.org/abs/1711.05615)), or deterministic ones
   ([Jawaid et al. 2026](https://arxiv.org/abs/2602.23006)). They keep the feature form
   $\phi = \varphi^\top\beta$, $\beta \sim \mathcal N(0, I_R)$, so the cost per step is unchanged
   ($O(PR)$, §10), and they are grid-free in any number of dimensions.
3. **SPDE with spatially varying coefficients.** The Matérn SPDE $(\kappa(x)^2 - \Delta)^{\alpha/2}\phi = \mathcal W$
   with a varying inverse length scale $\kappa(x)$ (Lindgren, Rue & Lindström 2011). On a mesh this gives a sparse
   precision matrix, so $J$ is applied by sparse solves rather than FFTs or eigenmodes. It extends the current SPDE
   prior most directly.
4. **Kernels with varying length scales** (Gibbs / Paciorek–Schervish). These are closed-form nonstationary
   kernels with a length-scale *field* $\ell(x)$. They are useful for the grid-free form when only kernel
   evaluations are needed.

**Hyperparameters become fields.** A length-scale field $\ell(x)$ or $\kappa(x)$ is itself an
infinite-dimensional latent, and Gaussian measures with different local smoothness or length scale are generally
mutually singular (§8). So it must enter *non-centred*. The field stays $\phi = J(\ell)\,w$ with
$w \sim \mathcal N(0, I)$, and $\ell$ gets its own low-dimensional or smooth whitened prior (for example
$\ln\ell$ as a coarse GP). In MGVI the metric then pulls back through $J = \partial\phi/\partial(w, \ln\ell)$,
which is option 2 of §8 with more columns. It is open whether the event metric informs $\ell$ well enough, or
whether $\ell$ needs empirical Bayes (option 1).

**Suggested path:**
* start with the stationary prior (§11);
* then a learned warp in $m_1$;
* then nonstationary Fourier features in the grid-free form;
* then an SPDE with a varying $\kappa(x)$ if a mesh-based prior is preferred.

At each step, check the same validation points as in §11 (the $\sigma_{\rm syst}$ maps, NUTS comparison,
refinement invariance), together with whether the narrow low-mass features sharpen without spurious structure at
high mass.

---

## 13. Caveats and open questions

* **Non-Gaussian directions.** These include skewed peak locations and bimodal components in parametric fits. Use
  geoVI, or a flow on the $\le N$-dimensional data-informed subspace with the prior on its complement. That stays
  equivalent to the prior.
* **Metric choice away from the fit:** the observed metric with the diagonal term dropped (§5.4), against the expected
  Fisher.
* **Update $G$ every iteration, or freeze it?** Freezing it after a few iterations would save cost.
* **Monte Carlo noise in $G$.** It is ignored at first order. Does it bias $\Sigma$ when $N_{\rm eff}$ is small?
* **Does deterministic VI avoid the frozen warm-up chains** that NUTS shows on the same geometry?
* **Positivity and normalization.** The expected count must be finite, and the constant-shift direction ($M_\phi
  \mathbf 1 = 0$) is fixed by the rate-marginalized form or by the explicit rate.

---

## 14. References

* Alvarez-Lopez et al. 2025, *Nowhere Left to Hide: Revealing Realistic Gravitational-wave Populations in High
  Dimensions and High Resolution with PixelPop*, [arXiv:2506.20731](https://arxiv.org/abs/2506.20731)
* Burt, Ober, Garriga-Alonso & van der Wilk 2020, *Understanding variational inference in function-space*,
  [arXiv:2011.09421](https://arxiv.org/abs/2011.09421)
* Carere & Lie 2024 (SIAM/ASA JUQ 2026), optimal low-rank posterior covariance approximation on Hilbert spaces,
  [arXiv:2411.01112](https://arxiv.org/abs/2411.01112)
* Carere & Lie 2025, *Optimal low-rank posterior mean and distribution approximation in linear Gaussian inverse
  problems on Hilbert spaces*, [arXiv:2503.24209](https://arxiv.org/abs/2503.24209)
* Cui, Martin, Marzouk, Solonen & Spantini 2014, *Likelihood-informed dimension reduction for nonlinear inverse
  problems*, [arXiv:1403.4680](https://arxiv.org/abs/1403.4680)
* Cui, Law & Marzouk 2016, *Dimension-independent likelihood-informed MCMC*,
  [arXiv:1411.3688](https://arxiv.org/abs/1411.3688)
* Edenhofer et al. 2024, *Re-Envisioning Numerical Information Field Theory (NIFTy.re)* (JAX implementation)
* Essick & Farr 2022, *Precision requirements for Monte Carlo sums within hierarchical Bayesian inference*,
  [arXiv:2204.00461](https://arxiv.org/abs/2204.00461)
* Essick, Farr, Fishbach, Holz & Katsavounidis 2022, *(An)isotropy measurement with gravitational wave
  observations*, PRD 107, 043016 (2023), [arXiv:2207.05792](https://arxiv.org/abs/2207.05792), App. A
* Farr 2019, *Accuracy requirements for empirically measured selection functions*,
  [arXiv:1904.10879](https://arxiv.org/abs/1904.10879)
* Frank, Leike & Enßlin 2021, *Geometric variational inference*, [arXiv:2105.10470](https://arxiv.org/abs/2105.10470)
* Heinzel et al. 2024a, *High resolution nonparametric inference of gravitational-wave populations in multiple
  dimensions*, [arXiv:2406.16813](https://arxiv.org/abs/2406.16813)
* Heinzel et al. 2024b, *Nonparametric analysis of correlations in the binary black hole population with
  LIGO-Virgo-KAGRA data*, [arXiv:2406.16844](https://arxiv.org/abs/2406.16844)
* Heinzel et al. 2025, *When (not) to trust Monte Carlo approximations for hierarchical Bayesian inference*,
  [arXiv:2509.07221](https://arxiv.org/abs/2509.07221)
* Jawaid, Karatas & Seewig 2026, *Regular Fourier features for nonstationary Gaussian processes*,
  [arXiv:2602.23006](https://arxiv.org/abs/2602.23006)
* Knollmüller & Enßlin 2019, *Metric Gaussian variational inference*,
  [arXiv:1901.11033](https://arxiv.org/abs/1901.11033)
* Paciorek & Schervish 2006, *Spatial modelling using a new class of nonstationary covariance functions*,
  Environmetrics 17, 483
* Pinski, Simpson, Stuart & Weber 2015a, *Kullback–Leibler approximation for probability measures on infinite
  dimensional spaces*, [arXiv:1310.7845](https://arxiv.org/abs/1310.7845)
* Pinski, Simpson, Stuart & Weber 2015b, *Algorithms for Kullback–Leibler approximation of probability measures in
  infinite dimensions*, [arXiv:1408.1920](https://arxiv.org/abs/1408.1920)
* Lindgren, Rue & Lindström 2011, *An explicit link between Gaussian fields and Gaussian Markov random fields: the
  stochastic partial differential equation approach*, JRSS B 73, 423
* Rahimi & Recht 2007, *Random features for large-scale kernel machines*, NeurIPS 2007
* Talbot & Golomb 2023, *Growing pains: understanding the impact of likelihood uncertainty on hierarchical Bayesian
  inference for gravitational-wave astronomy*, [arXiv:2304.06138](https://arxiv.org/abs/2304.06138)
* Ton, Flaxman, Sejdinovic & Bhatt 2018, *Spatial mapping with Gaussian processes and nonstationary Fourier
  features*, Spatial Statistics (2018), [arXiv:1711.05615](https://arxiv.org/abs/1711.05615)
* Wild, Hu & Sejdinovic 2022, *Generalized variational inference in function spaces: Gaussian measures meet Bayesian
  deep learning*, [arXiv:2205.06342](https://arxiv.org/abs/2205.06342)
