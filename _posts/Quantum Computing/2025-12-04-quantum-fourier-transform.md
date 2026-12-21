---
title: "Quantum Fourier Transform"
date: 2025-12-04 21:40 +0530
description: "Deriving the quantum Fourier transform and constructing an efficient circuit for it."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 11
---

```import-definitions
from: glossary
terms:
  - basis
  - control-qubit
  - deutsch-jozsa-algorithm
  - fft
  - hadamard-gate
  - hilbert-space
  - matrix
  - operator
  - phase-gate
  - quantum-algorithm
  - quantum-state
  - quantum-system
  - qubit
  - tensor-product
  - unitary-operator
  - vector
```

> Following are the 3 classes of Quantum Algorithms:
>
> 1. Based on Quantum versions of Fourier Transform:
>     - DJ Algos’s Hadamard Transform
>     - Shor’s algorithm form Factoring & Discrete Logarithms
> 2. Quantum Search Algorithm
> 3. Quantum simulations

## Introduction

- Has rich applications in areas of Signal/Information processing from spectroscopy to telecommunication.
- A mathematical/integral transform maps a function from its function space into another functions space. We can also map back to the orignal function space via inverse transform.
- <u>***Fourier Transform***:</u> A mathematical transform that decomposes a waveform (function/signal) into an alternate representation characterized by ***sine*** & ***cosine** functions* of varying frequencies.

    ***Ex:** Decomposing the waveform of a musical chord into terms of intensity of contituent pitches.*

- It is noted that a ***Fourier Transformed*** version of a problem is easier to solve than the ***Orignal*** version.

## Implementation Efficiency

- Fourier transform is being actively used due to its ***discrete*** version known as ***Discrete Fourier Transform (DFT)*** which is being implemented in a computationally efficient manner in the form of ***Fast Fourier Transform (FFT)***.
- ***Quantum Version*** of the ***Fourier Transform*** is ***Quantum Fourier Trasnform***.
- It is similar to the classical ***FFT***, but adds the advantage of ***Quantum Parallelism*** leading to a exponentially faster implementation.
- Given an input data of size $N = 2^n$ numbers,
    - *FFT* executes it in $N.log_2N = n.2^n$ steps
    - *QFT* executes it in $O(log_2^2(N)) = O(n^2)$ steps.

## An Informal Introduction

- The ***Discrete Fourier Transform*** acts on a vector $(x_0, \dots, x_{N-1})$ and maps it to the vector $(y_0, \dots, y_{N-1})$ according to the formula:

    $\boxed{y_k = \frac{1}{\sqrt{N}}\normalsize\sum_{j=0}^{N-1}x_j\large e^{2\pi i\frac{jk}{N}}}$

- Similarly, the quantum Fourier transform acts on a quantum state:

    $\ket{X} = \sum_{j=0}^{N-1}x_j\ket{j}$

    and maps it to the quantum state:

    $\ket{Y} = \sum_{k=0}^{N-1}y_k\ket{k}$

    according to the formula:

    $\boxed{y_k = \frac{1}{\sqrt{N}}\normalsize\sum_{j=0}^{N-1}x_j\large e^{2\pi i\frac{jk}{N}}}$

    or, simply for a basis state $\ket{X}$, the ***QFT*** can also be expressed as a map:

    $\boxed{QFT : \ket{j} \rarr \frac{1}{\sqrt{N}}\sum_{k=0}^{N-1}\large e^{2\pi i\frac{jk}{N}}\normalsize\ket{k}}$

    *As, notice from the above expression for* $y_k$ *each basis state* $x_j$ *contributes a factor of* $\large e^{2\pi i\frac{jk}{N}}$*to the state* $y_k$*.*

    which, for an $n$ qubit system can be written as:

    $\boxed{QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\sum_{k=0}^{2^n-1}\large e^{2\pi i\frac{jk}{2^n}}\normalsize\ket{k}}$

- Example:

    Suppose there are 2 states in $H^{\otimes n}$ : $\ket{\psi}$ & $\ket{\psi’}$, such that:

    $\ket{\psi’} = QFT\ket{\psi}$

    *Then, if (for$N = 2^{n}$):*

    $\ket{\psi} = x_1\ket{0} + x_2\ket{1} + \dots + x_{N-1}\ket{N-1}$

    *and,*

    $\ket{\psi'} = y_1\ket{0} + y_2\ket{1} + \dots + y_{N-1}\ket{N-1}$

    $\boxed{QFT: \sum_{j=0}^{n-1}x_j\ket{j} \rarr \sum_{k=0}^{n-1}x_k\ket{k}}$

    or, simply

    $\boxed{QFT: \ket{\psi} \rarr \ket{\psi'}}$

## Formal Definition

- The Quantum Fourier Transform $F$ on the Hilbert Space $H^{\otimes N}$ wrt to an n-Qubit quantum system is:

    $\boxed{F = \frac{1}{\sqrt{2^n}}\sum_{x,y = 0}^{2^n - 1}\large e^{\frac{2\pi i}{2^n}x.y}\ket{x}\bra{y}}$

    Here, as one might notice $\ket{x}$ & $\ket{y}$ represent the computation basis of $H^{\otimes n}$.

- Recall from the chapter matrices & operators that, the above equation represents an operator of order $2^n$ (or simply a $2^n \times 2^n$ matrix).
- Taking $w_n = \large e^{\frac{2\pi i}{2^n}}$, we can write the above operator $F$ as:

    $F = \Large \frac{1}{\sqrt{2^n}}\normalsize \left[\begin{matrix}1 & 1 & 1 & \dots & 1 \\ 1 & w_n & w_n^2 & \dots & w_n^{2^{n}-1} \\ 1 & w_n^2 & w_n^4 & \dots & w_n^{2(2^{n}-1)} \\ \vdots & \vdots & \vdots & \dots & \vdots \\ 1 &  w_n^{2^{n}-1} & w_n^{2(2^{n}-1)} & \dots & w_n^{(2^{n}-1)^{2}}   \end{matrix}\right]$

    *The above matrix is noted to be Unitary.*

## Simplifying the QFT Equation

- A few basic representations:
    1. If $\ket{j} = \ket{j_1j_2\dots j_n}$ , then $j$ can be expressed as

         $\boxed{j = j_1.2^{n-1} + j_2.2^{n-2} \dots + j_n.2^{0}}$

    2. For, the binary fraction:

        $\boxed{0.j_lj_{l+1}\dots j_{m} = \frac{j_l}{2} + \frac{j_{l+1}}{2^2} + \frac{j_{l+2}}{2^3} + \dots + \frac{j_m}{2^{m-l+1}}}$

- Now, recalling the previously derived representation of the ***QFT***, we get:

    $\boxed{QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\sum_{k=0}^{2^n-1}\large e^{2\pi i\frac{jk}{2^n}}\normalsize\ket{k}}$

    *now, taking:*

    $\ket{j} = \ket{j_1j_2\dots j_n}$   &     $\ket{k} = \ket{k_1k_2\dots k_n}$

    *further, as discussed above, we can represent* $k$*, in binary form as:*

     $\boxed{k = k_1.2^{n-1} + k_2.2^{n-2} \dots + k_n.2^{0} = \sum_{l=1}^{n}k_l2^{n-l}}$

    ⇒ $\Large \frac{k}{2^n} \normalsize = \sum_{l=1}^{n}k_l2^{-l}$

    Then, rewriting the **QFT** *function*, using the above assumptions, we get:

    $\boxed{QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\sum_{k_1, k_2, \dots k_n=0}^{1}\large e^{2\pi ij \sum_{l=1}^{n}k_l2^{-l}}\normalsize\ket{k_1k_2\dots k_n}}$

    *representing via Tensor Product:*

    $QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\sum_{k_1, k_2, \dots k_n=0}^{1}\large \prod_{l=1}^{n} e^{2\pi ij k_l2^{-l}}\normalsize\ket{k_1}\otimes\ket{k_2}\dots\ket{k_n}$

    notice that the individual $k-bit$ and the exponential terms can be grouped, giving us:

    $QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\sum_{k_1, k_2, \dots k_n=0}^{1}\large \otimes _{l=1}^{n} e^{2\pi ij k_l2^{-l}}\normalsize{\ket{k_l}}$

    $\implies QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\Large\otimes\normalsize _{l=1}^{n} \left[\sum_{k_l=0}^{1}\large e^{2\pi ij k_l2^{-l}}\normalsize{\ket{k_l}}\right]$

    $\implies QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\Large\otimes\normalsize _{l=1}^{n} \left[\ket{0} + \large e^{2\pi ij 2^{-l}}\normalsize{\ket{1}}\right]$

    *here, as discussed earlier*

    $j = j_1.2^{n-1} + j_2.2^{n-2} \dots + j_n.2^{0} = \sum_{\alpha=1}^{n}j_{\alpha}2^{n-\alpha}$

    ⇒ $j.2^{-l} = \sum_{\alpha=1}^{n}j_{\alpha}2^{n-\alpha - l}$

    $= \sum_{\alpha=1}^{n - l}j_{\alpha}2^{n-\alpha - l} + \sum_{\alpha=n-l+1}^{n}j_{\alpha}2^{n-\alpha - l}$

    $= \sum_{\alpha=1}^{n - l}j_{\alpha}2^{n-\alpha - l} + \left[\Large\frac{j_{n-l+1}}{2} \normalsize + \Large \frac{j_{n-l}}{2^2} \normalsize + \Large \dots \normalsize + \Large \frac{j_{n}}{2^l}\right]$

    *now, using the fractional representation we learnt earlier:*

    $= \sum_{\alpha=1}^{n - l}j_{\alpha}2^{n-\alpha - l} + \left[0.j_{n-l+1}j_{n-l}\dots j_n\right]$

    $=S +\left[0.j_{n-l+1}j_{n-l}\dots j_n\right]$

    *plugging this in the equation, we get:*

    $QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\Large\otimes\normalsize _{l=1}^{n} \left[\ket{0} + \large e^{2\pi i(S +\left[0.j_{n-l+1}j_{n-l}\dots j_n\right])}\normalsize{\ket{1}}\right]$

    *further, we have*

    $e^{2\pi i S} = cos(2\pi S) + isin(2\pi S) = 1$

    *thus, giving us the final equation:*

    $QFT : \ket{j} \rarr \frac{1}{\sqrt{2^n}}\Large\otimes\normalsize _{l=1}^{n} \left[\ket{0} + \large e^{2\pi i(\left[0.j_{n-l+1}j_{n-l}\dots j_n\right])}\normalsize{\ket{1}}\right]$

    *Expanding and writing:*

    ![Simplifying the QFT Equation - figure 1](/assets/posts/quantum/quantum-fourier-transform-01.png)

## Efficient Circuit for QFT

- We shall make use of 2 Gates to draw the circuit for ***Quantum Fourier Transform**:*
    1. Hadamard Gate

        $H = \frac{1}{\sqrt2} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$

        This matrix, helps transform a given state from the $\ket{0}-\ket{1}$ basis to the $\ket{\pm}$ basis.

        $\begin{matrix}H\ket{0} = \ket{+} & H\ket{1} = \ket{-} \end{matrix}$

    2. Discrete Phase Shift Gate

        $R_k =\begin{pmatrix}1 & 0 \\ 0 & e^{2\pi i/2^k} \end{pmatrix}$

        *which gives us,*

        $R_k\ket{0} = \ket{0}$    &    $R_k\ket{1} =  e^{\large\frac{2\pi i}{2^k}}\normalsize\ket{1}$

- The shorthand representation for application of Hadamard Gate on a given qubit $\ket{x_j}$:

    $H\ket{x_j} = \Large\frac{1}{\sqrt{2}}\normalsize\sum_{\beta = 0}^{1}(-1)^{x_j*\beta}\ket{\beta}$

    *further, we know that* $e^{i\pi} = cos(\pi) + isin(\pi) = -1$*, thus:*

    $H\ket{x_j} = \Large\frac{1}{\sqrt{2}}\normalsize\sum_{\beta = 0}^{1}e^{i\pi x_j*\beta}\ket{\beta}$

    ⇒ $H\ket{x_j} = \Large\frac{1}{\sqrt{2}}\normalsize\sum_{\beta = 0}^{1}e^{2i\pi x_j*\beta/2}\ket{\beta}$

    ⇒ $H\ket{x_j} = \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi x_j/2}\ket{1})$

    ⇒ $H\ket{x_j} = \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi[0.x_j]}\ket{1})$

- <u>**STEPS To Generate the Circuit:**</u>
    1. Suppose that we wish to generate a circuit for an n-Qubit Quantum System where the INPUT is $\ket{j_1j_2\dots j_n}$
    2. We start by drawing the inputs to the circuit in the order of most significant qubit $\rarr$ least significant qubit.

        ![Efficient Circuit for QFT - figure 2](/assets/posts/quantum/quantum-fourier-transform-02.png)

    3. Recursively follow the following steps:

        Starting from the topmost qubit, repeat the following steps:

        - Apply a Hadamard gate to current qubit

            $H\ket{x_j} = \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi[0.x_j]}\ket{1})$

        - Follow up by applying controlled Phase Shift gates ($R_k$), where the control qubit iterates through the remaining qubits below. Start with $k=2$ and increase $k$ every time you apply a gate using a lower qubit.

            $\ket{x_j} = \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi[0.x_j]}e^{2i\pi x_{j+1}/4}e^{2i\pi x_{j+2}/8}\dots\ket{1})$

            $= \Large\frac{1}{\sqrt{2}}\normalsize(\ket{0} + e^{2i\pi[0.x_jx_{j+1\dots}]}\ket{1})$

        - Following this procedure, you shall end up with the following circuit for $n=3$:

            ![Efficient Circuit for QFT - figure 3](/assets/posts/quantum/quantum-fourier-transform-03.png)

        - Notice, that the qubits are in reverse order from what is expected !
        - Thus, we apply swap gates starting by swapping top and bottom qubits and moving towards the center. This gives us the final and correct circuit (below example shows a complete circuit for $n=4$):

            ![Efficient Circuit for QFT - figure 4](/assets/posts/quantum/quantum-fourier-transform-04.png)

        - Total # of gates used = $\Large \frac{(n)(n-1)}{2}$ R-Gates + $n$ $H$ gates

          $= \Large \frac{(n)(n+1)}{2}$ Gates

        - Solved Circuit for $n=4$ With Detailed Steps :

            ![Efficient Circuit for QFT - figure 5](/assets/posts/quantum/quantum-fourier-transform-05.png)

            <u>Step 1</u>

            $\ket{\psi_0} = \ket{j_1j_2j_3j_4}$

            <u>Step 2</u>

            $\ket{\psi_1} = H\otimes I \otimes I \otimes I = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1]}\ket{1}]\ket{j_2j_3j_4}$

            <u>Step 3</u>

            Controlled-$R_2$ is applied with $j_2$ as control Qubit, giving us:

            $R_2\ket{j_2} = e^{\large\frac{2\pi}{4}\normalsize ij_2}\ket{j_2}$

            *Thus,*

            $\ket{\psi_2} = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1]}\ket{1}]e^{\large\frac{2\pi}{4}\normalsize ij_2}\ket{j_2}\ket{j_3j_4}$

            $\implies \ket{\psi_2} = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1]}\ket{1}e^{2i\pi j_2/4}\ket{1}]\ket{j_2j_3j_4}$

            $\implies \ket{\psi_2} = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2]}]\ket{j_2j_3j_4}$

            <u>Step 4</u>

            Controlled-$R_3$ is applied with $j_3$ as control Qubit. A similar result to last time is obtained:

            $\ket{\psi_3} = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2]}\ket{1}]e^{\large\frac{2\pi}{8}\normalsize ij_3}\ket{j_3}\ket{j_2j_4}$

            $\implies \ket{\psi_3} = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2]}\ket{1}e^{2i\pi j_3/8}\ket{1}]\ket{j_2j_3j_4}$

            $\implies \ket{\psi_3} = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2j_3]}]\ket{j_2j_3j_4}$

            <u>Step 5</u>

            This is similar to the previous 2 steps:

            $\ket{\psi_4} = \Large\frac{1}{\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2j_3j_4]}]\ket{j_2j_3j_4}$

            <u>Step 6</u>

            $\ket{\psi_5} = \Large\frac{1}{2}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2j_3j_4]}]\normalsize[\ket{0} + e^{2i\pi[0.j_2]}\ket{1}]\ket{j_3j_4}$

            $\vdots$

            <u>Step 8</u>

            $\ket{\psi_7} = \Large\frac{1}{2\sqrt{2}}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2j_3j_4]}]\normalsize[\ket{0} + e^{2i\pi[0.j_2j_3j_4]}\ket{1}]\normalsize[\ket{0} + e^{2i\pi[0.j_3j_4]}]\ket{j_4}$

            $\vdots$

            <u>Step 11</u>

            $\ket{\psi_{10}} = \Large\frac{1}{4}\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2j_3j_4]}]\normalsize[\ket{0} + e^{2i\pi[0.j_2j_3j_4]}\ket{1}]\normalsize[\ket{0} + e^{2i\pi[0.j_3j_4]}]\normalsize[\ket{0} + e^{2i\pi[0.j_4]}]$

            <u>Step 12</u>

            $\ket{\psi_{10}} = \Large\frac{1}{4}\normalsize[\ket{0} + e^{2i\pi[0.j_4]}]\normalsize[\ket{0} + e^{2i\pi[0.j_3j_4]}]\normalsize[\ket{0} + e^{2i\pi[0.j_2j_3j_4]}\ket{1}]\normalsize[\ket{0} + e^{2i\pi[0.j_1j_2j_3j_4]}]$

```definition
term: Phase shift
meaning: A change to a component's complex phase, which can alter its interference with other components.
```

```definition
term: Fourier transform
meaning: A change of representation decomposing a function or signal into frequency components.
```

```definition
term: DFT
full: Discrete Fourier transform
meaning: A transformation expressing a finite sequence in terms of discrete frequency components.
```

```definition
term: QFT
full: Quantum Fourier transform
meaning: The unitary version of the discrete Fourier transform acting on a quantum state's amplitudes.
global: true
```

```definition
term: Factoring
aliases:
  - factorization
  - factorisation
meaning: Decomposing an integer into factors, typically primes.
global: true
```
