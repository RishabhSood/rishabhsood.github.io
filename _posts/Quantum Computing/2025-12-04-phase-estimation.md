---
title: "Phase Estimation"
date: 2025-12-04 21:40 +0530
description: "Extracting the phase of a unitary eigenvalue using controlled powers and the inverse Fourier transform."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 12
---

```import-definitions
from: glossary
terms:
  - eigenvalue
  - eigenvector
  - hadamard-gate
  - hilbert-space
  - measurement
  - norm
  - qft
  - quantum-algorithm
  - quantum-computing
  - quantum-system
  - qubit
  - unitary-operator
```

> One of the most importatnt subroutines in quantum computation. It serves as a central building block for many quantum algorithms.
>
>
> The objective of the algorithm is as follows:
>
> - *Given a unitary operator **U**, the algorithm estimates* $\theta$, in:
>
>     $U\ket{\psi} = e^{2\pi i\theta}\ket{\psi}$
>
> - *Here,*
>     - $\ket{\psi}$ *is an eigenvector &*
>     - $e^{2\pi i\theta}$ *is its corresponding eigenvalue.*
>     - *Further, since* $U$ *is Unitary, all of its eigenvalues have a norm of 1.*

## Implementation Steps

- Take two registers.
- Regsiter 1 contains $t$ Qubits in state $\ket{0}$.
    - $t$ is chosen based on two criterias:
        - Number of accurate digits with which $\theta$ is to be estimated:

            i.e. $\theta = 0.\theta_1\theta_2\dots\theta_t$

        - (Normally, accuracy is acheived up to $n \le t$) The probability with which the method is to be successful:

            *To obtain* $\theta$ *accurate to n-bits (prior to measurement) with probability of success* $\ge (1 - \epsilon)$

            $t = n + \lceil{log(2 + \frac{1}{2\epsilon})}\rceil$

            *Probability of success is* $\ge 1 - \epsilon = 1 - \large \frac{1}{2(2^{t-n} - 1)}$

- Register 2 is intialized with $\ket{\psi}$ having as many Qubits as required to store $\ket{\psi}$.
- The overall circuit implementation consists of the 3 steps as illustrated below:

    <u>**Stage 1**</u> : Hadamard on all qubits of first register followed by controlled (by state in second register) unitary $U^{2^j}$ operations on qubit $j$.

    <u>**Stage 2**</u> : Inverse Quantum Fourier Transform on the first qubit register.

    <u>**Stage 3**</u> : Measurement on each qubit of first register

    ![Implementation Steps - figure 1](/assets/posts/quantum/phase-estimation-01.png)

- We shall now discuss all stages one by one:

    <u>**STAGE 1 (Phase Kickback Circuit)**</u>

    - Pre-requisite

        *We have,*

        $U\ket{\psi} = e^{2\pi i\theta}\ket{\psi}$

        *Further, we can write:*

        $U^j\ket{\psi} = U^{j-1}U\ket{\psi}$

        $=U^{j-1}e^{2\pi i\theta}\ket{\psi}$

        $=U^{j-2}e^{2 * 2\pi i\theta}\ket{\psi}$

        $\dots$

        $=e^{j*2\pi i\theta}\ket{\psi}$

        *logically, then we can write:*

        $U^{2^j}\ket{\psi} = e^{2^j * 2\pi i\theta}\ket{\psi}$

    *applying the Hadamard gates on register 1:*

    $\ket{\psi_1} = (H\ket{0})^{\otimes t} = \left (\large \frac{\ket{0} + \ket{1}}{\sqrt{2}} \right)^{\otimes t}$

    *now, applying the controlled (by state in second register) unitary $U^{2^j}$ operations on qubit $j$, we have:*

    $\ket{\psi_1}\ket{\psi} = \otimes_{j=0}^{t-1}\left (\large \frac{\ket{0} + \ket{1}}{\sqrt{2}} \right)U^{2^j}\ket{\psi}$

    *using the result we derived at the start of this stage, we obtain:*

    $\ket{\psi_1}\ket{\psi} = \otimes_{j=0}^{t-1}\left (\large \frac{\ket{0} + e^{2^j * 2\pi i\theta}\ket{1}}{\sqrt{2}} \right)\ket{\psi}$

    ⇒ $\boxed{\ket{\psi_1} = \large \frac{1}{\sqrt{2^t}}\normalsize\otimes_{j=0}^{t-1}(\ket{0} + e^{2^{j} * 2\pi i\theta}\ket{1})}$        *// Stage 1 Output Eqn 1*

    now, taking $k$ to denote the integer representation of $n$-bit binary numbers (intuition: sum of geometric progression), we can rewrite the above equation as:

    ⇒ $\boxed{\ket{\psi_1} = \large \frac{1}{\sqrt{2^t}}\normalsize\sum_{k=0}^{2^n-1}(e^{2\pi i\theta k}\ket{k})}$       *// Stage 1 Output Eqn 2*

    - Another simplification:

        *now, the binary notation of* $\theta$ *is* $0.\theta_1\theta_2\dots\theta_t$*, which can be then re-written as:*

        $2^k\theta = \theta_1\theta_2\theta_3\dots\theta_k.\theta_{k+1}\theta_{k+2}\dots$ *where,* $k \ge 0$

        $\implies e^{2\pi i(2^k\theta)} = e^{2\pi i(\theta_1\theta_2\theta_3\dots\theta_k.\theta_{k+1}\theta_{k+2}\dots)}$

        $\implies e^{2\pi i(2^k\theta)} = e^{2\pi i(\theta_1\theta_2\theta_3\dots\theta_k)}e^{2\pi i(0.\theta_{k+1}\theta_{k+2}\dots)}$

        $\implies e^{2\pi i(2^k\theta)} = e^{2\pi iS}e^{2\pi i(0.\theta_{k+1}\theta_{k+2}\dots)}$    *where,* $S$ *is some constant integer*

        *now, we have that:*

        $e^{2\pi i S} = cos(2\pi S) + isin(2\pi S) = 1$

        *thus,*

        $e^{2\pi i(2^k\theta)} = e^{2\pi i(0.\theta_{k+1}\theta_{k+2}\dots)}$

    *Substituting this in our obtained result, we get:*

    ⇒ $\ket{\psi_1} = \large \frac{1}{\sqrt{2^t}}\normalsize\otimes_{k=0}^{t-1}(\ket{0} + e^{2\pi i(0.\theta_{k+1}\dots\theta_{t})}\ket{1})$

    <u>**STAGE 2**</u>

    *hmm, this output looks same as what we obtain post applying Quantum Fourier Transform !.*

    - <u>**Inverse Quantum Fourier Transform**</u>
        - Recall that, Quantum Fourier Transform $F$ on the Hilbert Space $H^{\otimes N}$ wrt to an n-Qubit quantum system is given by:

             $\boxed{F = \frac{1}{\sqrt{2^n}}\sum_{j,\widetilde{\theta} = 0}^{2^n - 1}\large e^{\frac{2\pi i}{2^n}j.\widetilde{\theta}}\ket{j}\bra{\widetilde{\theta}}}$

        - Thus, the Inverse Fourier Transform will be given by:

            $\boxed{FT^\dagger= \frac{1}{\sqrt{2^n}}\sum_{j,\widetilde{\theta} = 0}^{2^n - 1}\large e^{\frac{-2\pi i}{2^n}j.\widetilde{\theta}}\ket{\widetilde{\theta}}\bra{j}}$

        - Further, recalling the Quantum Fourier Transform Circuit:

            ![Implementation Steps - figure 2](/assets/posts/quantum/quantum-fourier-transform-05.png)

            where, $k_t = \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi[0.j_{n-t+1}\dots j_{n}]})$

            As, evident from the circuit, the output was generated in the reverse order first, i.e. $\ket{k_tk_{t-1}\dots k_1}$ and then reversed via switch gates to obtain the desired ordering.

        - However, for Inverse Fourier Transform this reversing won’t be required ! (Why ?  It will apply another reversal to give the bits in right order). Mathematically, for the above circuit:

            $FT^\dagger\ket{k_tk_{t-1}\dots k_1} = \ket{j_1j_2\dots j_t}$

    Notice now, that the obtained representation for the first qubit register can be re-written in terms of:

    $k_x = \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi[0.\theta_{t-x}\dots j\theta_{t-1}]})$          *//synonymous to what we discussed*

    as:

    $\ket{\psi_1} = \ket{k_{t-1}k_{t-2}\dots k_0}$

    which, then upon applying Inverse Quantum Fourier Transform will give us:

    $\boxed{FT^\dagger\ket{k_{t-1}k_{t-2}\dots k_0} = \ket{\theta_1\theta_2\dots \theta_t}}$

    let’s now actually apply the transform on our Stage 1 Output Equation 2:

    $FT^\dagger\ket{\psi_1} = \left(\frac{1}{\sqrt{2^t}}\sum_{j,\widetilde{\theta} = 0}^{2^t - 1}\large e^{\frac{-2\pi i}{2^n}j.\widetilde{\theta}}\normalsize\ket{\widetilde{\theta}}\bra{j}\right)\left(\large \frac{1}{\sqrt{2^t}}\normalsize\sum_{j=0}^{2^n-1}(e^{2\pi i\theta j}\ket{j})\right)$

    $= \frac{1}{2^t}\sum_{j,\widetilde{\theta} = 0}^{2^t - 1}\large e^{\frac{-2\pi i}{2^n}j.\widetilde{\theta} + 2\pi i \theta j}\normalsize\ket{\widetilde{\theta}}$

    $= \boxed{\frac{1}{2^t}\sum_{j,\widetilde{\theta} = 0}^{2^t - 1}\large e^{ 2\pi ij(\theta  - \frac{\widetilde{\theta}}{2^t})}\normalsize\ket{\widetilde{\theta}}}$

    *Notice that, the probability of measuring a given* $\widetilde{\theta}$ *as output is given by:*

    $\boxed{p_{\widetilde{\theta}} = \frac{1}{2^{2t}}\left|\sum_{j,\widetilde{\theta} = 0}^{2^t - 1}\large e^{ 2\pi ij(\theta  - \frac{\widetilde{\theta}}{2^t})}\normalsize\right|^2}$

    *Finally, we can write that the probability of measuring* $\theta$ *accurate upto* $n$ $(n \lt t)$ *bits after completion of Phase estimation algorithm (post measurement):*

    $\ge p_{\widetilde{\theta}}(1 - \epsilon)$

    $= \frac{1}{2^{2t}}\left|\sum_{j,\widetilde{\theta} = 0}^{2^t - 1}\large e^{ 2\pi ij(\theta  - \frac{\widetilde{\theta}}{2^t})}\normalsize\right|^2  \left(1 - \large \frac{1}{2(2^{t-n} - 1)}\right)$

    $= 0.4\left(1 - \large \frac{1}{2(2^{t-n} - 1)}\right)$

    > <u>**Note:**</u>
    >
    > - To obtain (pre-measurement) $\theta$ *accurate to n-bits with probability of success* $\ge (1 - \epsilon)$ is based on the appropriate choice of $t$:
    >
    >     $t = n + \lceil{log(2 + \frac{1}{2\epsilon})}\rceil$
    >
    > - On the other hand, the probability of measuring $\theta$ accurate upto $n$ $(n \lt t)$ bits after completion of Phase estimation algorithm (post measurement) is given by:
    >
    >     $0.4\left(1 - \large \frac{1}{2(2^{t-n} - 1)}\right)$

    <u>**CIRCUIT FOR INVERSE FOURIER TRANSFORM**</u>

    As, we have discussed above, the inputs to our “Inverse Fourier Transform” Section of the circuit are of the form (number of accurate digits we wish to estimate = $t$):

    $\ket{\psi_1} = \ket{k_{t-1}k_{t-2}\dots k_0}$

    where,

    $k_x = \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi[0.\theta_{t-x}\dots j\theta_{t-1}]})$

    ![Implementation Steps - figure 3](/assets/posts/quantum/phase-estimation-03.png)

    Here, $R_t^\dagger$ is given by:

    $R_t^\dagger = \begin{pmatrix}1 & 0 \\ 0 & e^{\frac{-2\pi i}{2^t}}\end{pmatrix} = \begin{pmatrix}1 & 0 \\ 0 & e^{-2\pi i * 10^{-t}}\end{pmatrix}$   *//binary decimal representation*

    Following up, we shall look at a detailed case of the Quantum Fourier Circuit, given:

    - $t=3$

        <u>**Stage 2:**</u>

        ![Implementation Steps - figure 4](/assets/posts/quantum/phase-estimation-04.png)

        <u>**Complete Circuit:**</u>

        ![Implementation Steps - figure 5](/assets/posts/quantum/phase-estimation-05.png)

```definition
term: Inverse Fourier transform
meaning: The inverse transformation recovering the original representation from frequency coefficients.
global: true
```

```definition
term: Inverse quantum Fourier transform
aliases:
  - inverse QFT
  - IQFT
meaning: The inverse of the QFT, used to turn a phase pattern into a computational-basis outcome.
```

```definition
term: Phase estimation
aliases:
  - quantum phase estimation
  - QPE
meaning: A quantum algorithm estimating the eigenphase of a unitary given an eigenstate and controlled powers of that unitary.
global: true
```

```definition
term: Phase kickback
meaning: An eigenvalue phase acquired during a controlled operation appears as a relative phase on the control register.
```
