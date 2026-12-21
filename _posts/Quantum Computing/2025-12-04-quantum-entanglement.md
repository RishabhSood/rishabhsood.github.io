---
title: "Quantum Entanglement"
date: 2025-12-04 21:40 +0530
description: "From the EPR argument to Bell states, bipartite systems and tests for entanglement."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 8
---

```import-definitions
from: glossary
terms:
  - basis
  - column-vector
  - density-operator
  - eigenvalue
  - eigenvector
  - entanglement
  - hilbert-space
  - identity-operator
  - matrix
  - measurement
  - operator
  - outer-product
  - pauli-matrices
  - pure-state
  - quantum-mechanics
  - quantum-state
  - quantum-system
  - qubit
  - span
  - spectral-decomposition
  - superposition
  - tensor-product
```

> A ***Quantum System*** **can’t** always be expressed as a ***tensor product*** of it’s ***constituents***. Such systems are said to be in an **entangled state** (otherwise seperable state).
>

### INTRODUCTION

*Consider a two-particle system* $\psi$ *consisting of two particles* **$x$ & $y$***, where each particle can be found in one of two possible states, as depicted by their state representation:*

$\ket{x} = c_0\ket{x_0} + c_1\ket{x_1}$

$\ket{y} = c’_0\ket{y_0} + c’_1\ket{y_1}$

*Further assume* **$\psi$** *has the state:*

$\ket{\psi} = \ket{x_0}\ket{y_0} + \ket{x_1}\ket{y_1}$

*This, can then be re-written as*

$\ket{\psi} = 1*\ket{x_0}\ket{y_0} + 0*\ket{x_0}\ket{y_1} + 0*\ket{x_1}\ket{y_0} + 1*\ket{x_1}\ket{y_1}$

Let’s now look at some results for the example at hand:

- $\ket{\psi}$ *cannot be rewritten as a tensor product of its constituents.*

    *Attempting to express the given quantum system as a tensor product of its constituents, we get:*

    $\ket{x} \otimes \ket{y} = c_0c'_0*\ket{x_0}\ket{y_0} + c_0c'_1*\ket{x_0}\ket{y_1} + c_1c'_0*\ket{x_1}\ket{y_0} + c_1c'_1*\ket{x_1}\ket{y_1}$

    *equating this to* $\ket{\psi}$*, we get:*

    $\begin{matrix}c_0c’_0 = c_1c’_1 = 1 & c_0c'_1 = c_1c'_0 = 0\end{matrix}$

    *These equations have no solution, thus giving us that* $\ket{\psi}$ *cannot be rewritten as a tensor product of its constituents.*

- *The individual states of the two particles* **$x$ & $y$** *are intimately related to one another, or **entangled**.*

    > Spooky action at distance : *Irrespective of their actual distance in space, measurement outcome of one particle will always determine the measurement’s outcome for the other one.*
    >

    Assume the case, where we measure the first particle $x$ and find it in the **state $x_0$** *(50% probability)*.

    - Clearly, as the term **$\ket{x_0}\ket{y_1}$** has a **0 coefficient** in the two-particle system , thus there is no chance that the particle $y$ can now be found in state $y_1$.
    - We then, conclude that particle **$y$** is in **state $y_0$**.
    - Similarly, had the particle **$x$** been found in state **$x_1$**, we would have concluded that particle **y** is in state **$y_1$.**
    - Further, note that this situation is perfectly **symmetric**, i.e. the result would be same if we measured the second particle first.

    Thus, we notice that just by measuring one particle of the two-particle system, we are able to determine the state of the other particle!

### EPR (Einstein Podolsky & Rosen)

> **Realism :** *According to EPR, Properties of physical systems have definite values (objective reality) whether you observe the system or not (sharply defined value pre-measurement).*
>
>
> **Locality :** *Measurement of a paticle A in no way disturbs the state of a spatially separated particle B.*
>
- Contradiction to the core value held by EPR:

    *Consider, a qubit* $\psi$ *in state:*

     **$\ket{\psi} = \ket{0} = \large \frac{\ket{+} + \ket{-}}{\sqrt{2}}$

    Post measurement wrt to operator $X$, the system does assume a definite state (either $\ket{+}$ or $\ket{-}$ with equal probability), however pre-measurement this is not the case. This is in direct contradiction to the values held by EPR (stated above).

- *EPR demonstrated that **quantum mechanics** predicts that **if two particles interact and then separate**, **measurement of one of the particles** will determine the **values that the properties of the other particles** must assume. (This is the case, even if the particles are **spatially separated** and **non-interacting** at the time of measurement).*

**MEASUREMENTS OF POSITION & MOMENTUM**

- For a given particle, position $x$ and momentum $p$ ***do not*** ***commute**,* i.e.:

    $[x, p] = i\hbar$

    - **Proof :** <u>*Two operators have simultaneous eigenstates (eigenvectors), if they commute.*</u>

        Consider, two operators $A$ & $B$. Now, by Spectral decomposition theorem, both $A$ *&* $B$ *can be written in the terms of their eigenvalues and eigenvectors, as follows:*

        $\begin{matrix}A = \sum_{i=1}^{n}\lambda_i\ket{u_i}\bra{u_i} & B=\sum_{i=1}^{n}\mu_i\ket{u_i}\bra{u_i}\end{matrix}$

        *Where,* $\ket{u_i}$ *is the common set of eigenvectors &* $\lambda_i, \mu_i$ *are the corresponding eigenvalues of* $A$ *&* $B$*. Then, we can write:*

        $AB = \sum_{i=1}^{n}\lambda_i\mu_i\ket{u_i}\bra{u_i} =\sum_{i=1}^{n}\mu_i\lambda_i\ket{u_i}\bra{u_i} = BA$

        ⇒ $AB = BA$

        ⇒ $[A, B] = 0$    *—(Hence, proved)*

    - Thus, using the above derived result, we can say that $x$ & $p$ do not have simultaneous eigenstates.
    - ***Hence, we concluded that if a definite value is assumed for one of the variables, then the other variable cannot be in a definite eigenstate.***
- <u>BASIC SCENARIO proposed by EPR:</u>
    - Consider two particles $A$ & $B$ with initial positions $x_A$, $x_B$ and momentums $p_A$ & $p_B$ respectively.
    - Let, particles $A$ & $B$ interact, and then spatially separate.
    - We assume that:
        - There are no further interactions between the two particles, i.e. not even a light ray can connect them over the time span when the measurements are made.
    - Then, the EPR system (post interaction), has definite values for the following properties:
        - Relative position of the two particles, given by $x_A - x_B$.
        - Total momentum of the two particles, given by $p_A + p_B$.
    - We now, note that if a measurement is made for any one property of one of the particles, then we can ascertain the value for the same property of the other particle without measurement.

        *Say, that we measure* $p_A$*, then as we know the total momentum to be* $p_A + p_B$*, we can quite easily calculate the value of* $p_B$*, without measuring particle B.*

- <u>CONTRADICTION with Quantum Theory</u>
    - This, lead to EPR to beleive that the values of position and momentum have definite values regardless of whether or not they are measured !

        **Contradictorily**

        Quantum theory tells us that the wavefunction of each particle exist in superposition and a property can have a definite value only once it’s measured.

    - This contradiction, thus lead EPR to declare Quantum theory to be *incomplete*, they believed in existence of some physical variables (***called hidden variables**)* which allow us to describe the definite properties of each particle.

### David Bohm’s Experiment

- The Scenario given by EPR, however is difficult to test experimentally. Thus, a simpler experiment was proposed by David Bohm involving particles with correlated spins.
- Scenario:
    - A spin-0 particle decays into two spin-1/2 particles.
    - These particles travel in opposite directions (conservation of linear momentum) and spin in opposite directions (conservation of angular momentum).
- Interpretation:
    - Such a system can represented in terms of the computational basis with the singlet state:

        $\ket{\psi} = \large \frac{\ket{0}\ket{1} - \ket{1}\ket{0}}{\sqrt{2}}$

        *here, note that by convention qubit state **0 is the spin-up state** and **1 is the spin-down state**.*

        - We observe that on making a measurement of $Z$ operator on the first particle (leaving the second one alone), i.e. $Z\otimes I \ket{\psi}$:
            - A measurement of $0$ leads to the conclusion that the second particle must be in state $\ket{1}$.
            - Similarly a measurement of 1 would lead the second particle to be in state $\ket{0}$.
    - Now, we can re-write $\ket{\psi}$ in terms of eigenvectors of the $X$ operator ( the $\ket{\pm}$ states), as:

        $\ket{\psi} = \large \frac{\ket{+}\ket{-} - \ket{-}\ket{+}}{\sqrt{2}}$

        *recall that:* $\begin{matrix}\ket{0} = \large \frac{\ket{+} + \ket{-}}{\sqrt{2}} & \& & \ket{1} = \large \frac{\ket{+} - \ket{-}}{\sqrt{2}}\end{matrix}$

        - Interestingly, on making a measurement of $Z$ operator on the first particle (leaving the second one alone), i.e. $Z\otimes I \ket{\psi}$:
            - A measurement of $+$ leads to the conclusion that the second particle must be in state $\ket{-}$.
            - Similarly a measurement of $-$ would lead the second particle to be in state $\ket{+}$.
    - Not only do the particles seem to have correlated measurement results in the $z$ direction, they do so too in the $x$ direction! This indicates that:
        - The particles cannot be in definite states prior to measurement.
        - The states are a part of a larger composite system.

### BELL’s Theorem

- Here, we consider spin measurements along three nonorthogonal directions, which are conventionally labeled a, b, and c. For illustration purposes, let’s say we take measurements along $Z$, $Q$ & $X$, where the Q direction makes $45\degree$with the $X$ & $Z$ axes:

    ![BELL’s Theorem - figure 1](/assets/posts/quantum/quantum-entanglement-01.png)

- Assume the same scenario considered in David Bohm’s experiment:
    - A spin-0 particle decays into two spin-1/2 particles.
    - These particles travel in opposite directions (conservation of linear momentum) and spin in opposite directions (conservation of angular momentum).
- <u>**CASE 1 : EPR’s Assumption (Local Hidden Variables)**</u>
    - When two particles are emitted, they know what their state is going to be in all three directions.
    - Following are the 8 possible combination of spin states each particle could have:

        ![BELL’s Theorem - figure 2](/assets/posts/quantum/quantum-entanglement-02.png)

    - Then, we can define the following probabilities:
        1. $P(Z+, X+)$, i.e. the first particle is measured wrt $Z$ to get $Z+$ and the second particle gives $X+$ on measurement along $X$.

            The events satifying this condition are $E3, E4$, thus:

            $P(Z+, X+) = \large \frac{E3 + E4}{8}$

        2. Similarly:

            $P(Z+, Q+) = \large \frac{E2 + E4}{8}$

        3. and,

            $P(Q+, X+) = \large \frac{E3 + E7}{8}$

    - For this scenario, the Bell’s inequality is given by:

        $P(Z+, X+) \le P(Z+, Q+) + P(Q+, X+)$

- <u>**CASE 2 : Laws of Quantum Mechanics**</u>
    - Let’s say the first particle is measured along the $Z$ direction to get $+Z$. Now, if a measurement is made along $Q$ for particle $2$:
        - Following EPR, we get an equal chance of getting $Q+$ & $Q-$.
        - However, this isn’t what happens in Quantum Mechanics ! Here, the measurement of the particle follows the probability laws of the wave function for a particle rotated by $\theta\degree$. Giving us:

            $P(Z+, X+) = sin^2(\large\frac{90\degree}{2})$

            $P(Z+, Q+) = sin^2(\large\frac{45\degree}{2})$

            $P(Q+, X+) = sin^2(\large\frac{45\degree}{2})$

    - Substituting in bell’s inequality, we get:

        $sin^2(\large\frac{90\degree}{2}) \le sin^2(\large\frac{45\degree}{2}) + sin^2(\large\frac{45\degree}{2})$

        ⇒ $0.5 \le 0.293$,       not true !

        Thus, violating Bell’s inequality, which was derived under the assumption of local realism (hence, ruling out Einstein’s (EPR) assumptions).

### Bi-Partite System

> A system consisting of **two subsystems** is called a ***bi-partite* system**.
>
- Suppose, that for the given two subsystems $A$ & $B$, the hilbert space are $H_A$ & $H_B$ with orthornormal basis $\ket{a_i}$ & $\ket{b_j}$ respectively. Then, as learnt while studying *Tensor Products,* the orthornomal basis for the composite system $H = H_A \otimes H_B$ is defined as:
    - $\ket{\alpha_{ij}} = \ket{a_i}\otimes \ket{b_j} = \ket{a_ib_j}$
- *Here, the basis for both the subsystems are orthornormal, thus we can write:*

    $\braket{\alpha_{ij}|\alpha_{kl}} = \braket{a_i|a_k}\braket{b_j|b_l} = \delta_{ij}\delta_{kl}$

    *where,* $\delta_{xy} = 1,$ *iff* $x = y$ *otherwise* $0$.

- The quantum state of the composite system can be expanded in terms of the basis states as follows:

    $\ket{\psi} = \sum_{i,j}\ket{a_ib_j}\braket{a_ib_j|\psi}$

- Probability of finding the system in state $a_ib_j$ is given by:

    $Pr(a_i, b_j) = |\braket{a_ib_j|\psi}|^2$

- An operator $A$, can now be written in the basis $\ket{a_ib_j}$, as discussed in the matrices and operators chapter:

    $\hat{A} = \hat{I}\hat{A}\hat{I} = (\sum_i\ket{a_ib_j}\bra{a_ib_j})\hat{A}(\sum_j\ket{a_kb_l}\bra{a_kb_l})$

    $=\sum_{i,j,k,l}\ket{a_ib_j}\bra{a_ib_j}\hat{A}\ket{a_kb_l}\bra{a_kb_l}$

    *Here, the matrix element is given by:*

    $A_{i,j,k,l} = \braket{a_ib_j|A|a_kb_l}$

**BELL BASIS / BELL STATES / EPR STATES**

- The members of the basis of this bi-partite system are:

    $\ket{\beta_{00}} = \large \frac{\ket{00} + \ket{11}}{\sqrt2}$

    $\ket{\beta_{01}} = \large \frac{\ket{01} + \ket{10}}{\sqrt2}$     ***—(triplet state : spin-1, other two are*** $\ket{11}$ ***&*** $\ket{00}$***)***

    $\ket{\beta_{10}} = \large \frac{\ket{00} - \ket{11}}{\sqrt2}$

    $\ket{\beta_{11}} = \large \frac{\ket{01} - \ket{10}}{\sqrt2}$     ***—(singlet state : spin-0)***

- These can be written compactly, as follows:

    $\ket{\beta_{xy}} = \Large \frac{\ket{0y} + (-1)^x\ket{1\bar y}}{\sqrt{2}}$        *(*$\bar y$ *denotes “not”* $y$*)*

    *here,*

    **$x$** *is called the* ***phase bit***

    & **$y$** *is called the* ***parity bit***

- Illustration

    ![Bi-Partite System - figure 3](/assets/posts/quantum/quantum-entanglement-03.png)

    <u>Sol.</u>

    *Recall that* $\begin{matrix} Z\ket{0} = \ket{0} & Z\ket{1} = -\ket{1}\end{matrix}$

    *in other words,*

    $Z\ket{y} = (-1)^y\ket{y}$

    *Thus,*

    $Z \otimes Z \ket{\beta_{xy}} = \Large \frac{Z \otimes Z (\ket{0y} + (-1)^x\ket{1\bar y})}{\sqrt{2}}$

    $= \Large \frac{(-1)^y\ket{0y} - (-1)^{x + \bar y}\ket{1\bar y}}{\sqrt{2}}$

    *clearly, as* $\bar y$ *is simply* *“not”* $y$*, thus* $-(-1)^{\bar y} = (-1)^y$

    ⇒ $Z \otimes Z \ket{\beta_{xy}} = \Large \frac{(-1)^y\ket{0y} + (-1)^{x + y}\ket{1\bar y}}{\sqrt{2}}$

    $= (-1)^y\ket{\beta_{xy}}$        *——(Hence, proved)*

### DETECTING AN ENTANGLED STATE

Only a few states $\ket{\psi} \in H_A \otimes H_B$ are ***entangled*** (if not, they are called ***product/seperable states***). A simple test exsists for states in $\mathbb{C}^4$:

⇒ Let, $\ket{\psi} = \begin{pmatrix}a\\b\\c\\d\end{pmatrix}$

This state is ***separable*** $iff$:

$ad = bc$

- Illustration 1

    ***Q. Show that the Bell states are not separable (in other words entangled).***

    <u>Sol.</u>

    Let’s represent each Bell state as a column vector, and then check whether $ad = bc$:

    $\begin{matrix}\ket{\beta_{00}} = \large \frac{\ket{00} + \ket{11}}{\sqrt2} = \frac{1}{\sqrt2}\small\begin{pmatrix}1\\0\\0\\1\end{pmatrix} & \frac{1}{\sqrt2}*\frac{1}{\sqrt2}\ne0*0 & \small \rarr \textrm{thus, entangled}\end{matrix}$

    $\begin{matrix}\ket{\beta_{01}} = \large \frac{\ket{01} + \ket{10}}{\sqrt2} = \frac{1}{\sqrt2}\small\begin{pmatrix}0\\1\\1\\0\end{pmatrix} & 0*0\ne\frac{1}{\sqrt2}*\frac{1}{\sqrt2} & \small \rarr \textrm{thus, entangled}\end{matrix}$

    $\begin{matrix}\ket{\beta_{10}} = \large \frac{\ket{00} - \ket{11}}{\sqrt2} = \frac{1}{\sqrt2}\small\begin{pmatrix}1\\0\\0\\-1\end{pmatrix} & \frac{1}{\sqrt2}*\frac{-1}{\sqrt2}\ne0*0 & \small \rarr \textrm{thus, entangled}\end{matrix}$

    $\begin{matrix}\ket{\beta_{11}} = \large \frac{\ket{01} - \ket{10}}{\sqrt2} = \frac{1}{\sqrt2}\small\begin{pmatrix}0\\1\\-1\\0\end{pmatrix} & 0*0\ne\frac{1}{\sqrt2}*\frac{-1}{\sqrt2} & \small \rarr \textrm{thus, entangled}\end{matrix}$

- Illustration 2

    ![DETECTING AN ENTANGLED STATE - figure 4](/assets/posts/quantum/quantum-entanglement-04.png)

    <u>Sol.</u>

    *Recall that the Hadamard Matrix is given as follows:*

    $H = \frac{1}{\sqrt2}\begin{pmatrix} 1 & 1 \\ 1 & -1\end{pmatrix}$

    *and,*

    $\begin{matrix}H\ket{0} = \Large \frac{\ket{0} + \ket{1}}{\sqrt{2}} & H\ket{1} = \Large \frac{\ket{0} - \ket{1}}{\sqrt{2}}\end{matrix}$

    *Thus,*

    $H \otimes H \ket{00} = \left(\Large \frac{\ket{0} + \ket{1}}{\sqrt{2}}\right)*\left(\Large \frac{\ket{0} + \ket{1}}{\sqrt{2}}\right)$

    $=\Large\frac{1}{2}\normalsize\left(\ket{00} + \ket{01} + \ket{10} + \ket{11}\right) = \large\frac{1}{2}\small\begin{pmatrix}1\\1\\1\\1\end{pmatrix}$

    *Clearly, here* $ad = bc$*:*

    $\large\frac{1}{2}*\frac{1}{2} = \frac{1}{2}*\frac{1}{2}$    ⇒ The given state is separable

### THE PAULI REPRESENTATION

> *This representation provides a means to write down the density operator of a single/two qubit systems in terms of Pauli Matrices.*
>

<u>**SINGLE QUBIT**</u>

- ***Pauli representation*** for a single qubit is given by:

    $\rho = \large\frac{1}{2}\normalsize\sum_{i=0}^{3}c_i\sigma_i$

    $c_i = Tr(\rho\sigma_i) = \braket{\sigma_i}$

    *Where,*

    - *Recalling a few useful facts learnt earlier:*
        - The Pauli Matrices:

            $\begin{matrix}\sigma_0 = \begin{pmatrix}1 & 0 \\ 0 & 1 \end{pmatrix} & \sigma_1 = \begin{pmatrix}0 & 1 \\ 1 & 0 \end{pmatrix} \\ \\ \sigma_2 = \begin{pmatrix}0 & -i \\ i & 0 \end{pmatrix} & \sigma_3 =  \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix}\end{matrix}$

        - Effect of Pauli Operators:
            1. <u>***The Identity Operator $(\sigma_0 = I)$***</u>

                $\sigma_0\ket{0} = \ket{0}$,              $\sigma_0\ket{1} = \ket{1}$

            2. <u>***The Not Operator $(\sigma_1 = \sigma_X = X)$***</u>

                $\sigma_X\ket{0} = \ket{1}$,              $\sigma_X\ket{1} = \ket{0}$

            3. <u>**$*(\sigma_2 = \sigma_Y = Y)*$**</u>

                $\sigma_Y\ket{0} = i\ket{1}$,         $\sigma_Y\ket{1} = -i\ket{0}$

            4. <u>**$*(\sigma_3 = \sigma_Z = Z)*$**</u>

                $\sigma_Z\ket{0} = \ket{0}$,              $\sigma_Z\ket{1} = -\ket{1}$

        - Density operator for a pure state $\ket{\psi}$ is denoted as $\rho$ and as given as:

            **$\rho = \ket{\psi}\bra{\psi}$**

- Illustration

    ![THE PAULI REPRESENTATION - figure 5](/assets/posts/quantum/quantum-entanglement-05.png)

    <u>**Sol.**</u>

    $c_0 = Tr(\rho I) = Tr(\rho) = \frac{3}{4} + \frac{1}{4} = 1$

    $c_1 = Tr(\rho\sigma_1) = Tr\begin{pmatrix}0 & \frac{3}{4} \\ \frac{1}{4} & 0\end{pmatrix} = 0$

    $c_2 = Tr(\rho\sigma_2) = Tr\begin{pmatrix}0 & \frac{-3i}{4} \\ \frac{i}{4} & 0\end{pmatrix} = 0$

    $c_3 = Tr(\rho\sigma_3) = Tr\begin{pmatrix}\frac{3}{4} & 0 \\ 0 & \frac{-1}{4}\end{pmatrix} = \frac{3}{4} - \frac{1}{4} = \frac{1}{2}$

    *Thus,*

    $\rho = \sigma_0 - \frac{1}{2}\sigma_3 = I - \frac{1}{2}Z$

<u>**TWO QUBIT SYSTEM**</u>

- ***Pauli representation*** for a two qubit system is given by:

    $\rho = \large\frac{1}{4}\normalsize\sum_{i,j}c_{ij}\sigma_i\otimes\sigma_j$

    *Where,*

    $c_{ij} = Tr(\rho\sigma_i\otimes\sigma_j) = \braket{\sigma_i \otimes \sigma_j}$

- If, the **Density Operator** $\rho$ is of a **separable state**, then

    $|c_{11}| + |c_{22}| + |c_{33}| \le 1$

- Some useful matrices:

    $\sigma_1\otimes \sigma_1 = \begin{pmatrix}0 & 1 \\ 1 & 0 \end{pmatrix} \otimes \begin{pmatrix}0 & 1 \\ 1 & 0 \end{pmatrix} = \begin{pmatrix}0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 1 & 0 & 0 & 0 \end{pmatrix}$

    $\sigma_2\otimes \sigma_2 = \begin{pmatrix}0 & -i \\ i & 0 \end{pmatrix} \otimes \begin{pmatrix}0 & -i \\ i & 0 \end{pmatrix} = \begin{pmatrix}0 & 0 & 0 & -1 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ -1 & 0 & 0 & 0 \end{pmatrix}$

    $\sigma_3\otimes \sigma_3 = \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix} \otimes \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix} = \begin{pmatrix}1 & 0 & 0 & 0 \\ 0 & -1 & 0 & 0 \\ 0 & 0 & -1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$

- Illustration

    ![THE PAULI REPRESENTATION - figure 6](/assets/posts/quantum/quantum-entanglement-06.png)

    <u>**Sol.**</u>

    - Part 1

        *Let’s first calculate the density matrix for the given state. We had earlier calculated:*

        $H\otimes H \ket{00} = \Large\frac{1}{2}\normalsize\left(\ket{00} + \ket{01} + \ket{10} + \ket{11}\right)$

        *Thus,*

        $\rho = \ket{\psi}\bra{\psi}$

        $= \Large\frac{1}{2}\normalsize\left(\ket{00} + \ket{01} + \ket{10} + \ket{11}\right)\Large\frac{1}{2}\normalsize\left(\bra{00} + \bra{01} + \bra{10} + \bra{11}\right)$

        $=\frac{1}{4}\begin{pmatrix}1&1&1&1\\1&1&1&1\\1&1&1&1\\1&1&1&1\end{pmatrix}$

        *Now,*

        - $c_{11} = Tr(\rho\sigma_1\otimes\sigma_1)$

            $=Tr\left(\frac{1}{4}\begin{pmatrix}1&1&1&1\\1&1&1&1\\1&1&1&1\\1&1&1&1\end{pmatrix}\begin{pmatrix}0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 1 & 0 & 0 & 0 \end{pmatrix}\right)$

            $=Tr\left(\frac{1}{4}\begin{pmatrix}1&1&1&1\\1&1&1&1\\1&1&1&1\\1&1&1&1\end{pmatrix}\right) = \frac{1}{4} + \frac{1}{4} + \frac{1}{4} + \frac{1}{4} = 1$

        - $c_{22} = Tr(\rho\sigma_2\otimes\sigma_2)$

            $=Tr\left(\frac{1}{4}\begin{pmatrix}1&1&1&1\\1&1&1&1\\1&1&1&1\\1&1&1&1\end{pmatrix}\begin{pmatrix}0 & 0 & 0 & -1 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ -1 & 0 & 0 & 0 \end{pmatrix}\right)$

            $=Tr\left(\frac{1}{4}\begin{pmatrix}-1&1&1&-1\\-1&1&1&-1\\-1&1&1&-1\\-1&1&1&-1\end{pmatrix}\right) = \frac{-1}{4} + \frac{1}{4} + \frac{1}{4} + \frac{-1}{4} = 0$

        - $c_{33} = Tr(\rho\sigma_3\otimes\sigma_3)$

            $=Tr\left(\frac{1}{4}\begin{pmatrix}1&1&1&1\\1&1&1&1\\1&1&1&1\\1&1&1&1\end{pmatrix}\begin{pmatrix}1 & 0 & 0 & 0 \\ 0 & -1 & 0 & 0 \\ 0 & 0 & -1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}\right)$

            $=Tr\left(\frac{1}{4}\begin{pmatrix}1&-1&-1&1\\1&-1&-1&1\\1&-1&-1&1\\1&-1&-1&1\end{pmatrix}\right) = \frac{1}{4} + \frac{-1}{4} + \frac{-1}{4} + \frac{1}{4} = 0$

        *Clearly,*

        $|c_{11}| + |c_{22}| + |c_{33}| = 1 \le 1$

        *Thus, proving that* $H\otimes H \ket{00}$*is a separable state*

    - Part 2

        *Let’s first calculate the density matrix for the given state.*

        $\rho = \ket{\psi}\bra{\psi} = \large \frac{\ket{00} + \ket{11}}{\sqrt2}*\large \frac{\bra{00} + \bra{11}}{\sqrt2}$

        $=\frac{1}{2} \begin{pmatrix}1&0&0&1\\0&0&0&0\\0&0&0&0\\1&0&0&1\end{pmatrix}$

        ![THE PAULI REPRESENTATION - figure 7](/assets/posts/quantum/quantum-entanglement-07.png)

        ![THE PAULI REPRESENTATION - figure 8](/assets/posts/quantum/quantum-entanglement-08.png)

### ENTANGLEMENT FIDELITY

- Consider a density operator for a single qubit that is diagonal with respect to the computational basis:
$\rho = f\ket{0}\bra{0} + (1 − f ) \ket{1}\bra{1}$
The parameter $f$ is known as the entanglement fidelity.
- For example, if
$\rho = \large\frac{3}{4}\normalsize\ket{0}\bra{0} + \large\frac{1}{4}\normalsize\ket{1}\bra{1}$
the entanglement fidelity is: $\large\frac{3}{4}$

### USING BELL STATES FOR DENSITY OPERATOR REPRESENTATION

- Some useful matrices:

    $I \otimes I = \begin{pmatrix}1 & 0 \\ 0 & 1 \end{pmatrix} \otimes \begin{pmatrix}1 & 0 \\ 0 & 1 \end{pmatrix} = \begin{pmatrix}1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$

- Deriving Outer product of Bell states in terms of Pauli Operators
    - State $\ket{\beta_{00}}$

        ![USING BELL STATES FOR DENSITY OPERATOR REPRESENTATION - figure 9](/assets/posts/quantum/quantum-entanglement-09.png)

    - State $\ket{\beta_{01}}$

        ![USING BELL STATES FOR DENSITY OPERATOR REPRESENTATION - figure 10](/assets/posts/quantum/quantum-entanglement-10.png)

    - State $\ket{\beta_{10}}$

        ![USING BELL STATES FOR DENSITY OPERATOR REPRESENTATION - figure 11](/assets/posts/quantum/quantum-entanglement-11.png)

    - State $\ket{\beta_{11}}$

        ![USING BELL STATES FOR DENSITY OPERATOR REPRESENTATION - figure 12](/assets/posts/quantum/quantum-entanglement-12.png)

- Summarizing the above derived results
    1. $\ket{\beta_{00}}\bra{\beta_{00}} = \frac{1}{4}(I\otimes I + X\otimes X - Y \otimes Y + Z \otimes Z)$
    2. $\ket{\beta_{01}}\bra{\beta_{01}} = \frac{1}{4}(I\otimes I + X\otimes X + Y \otimes Y - Z \otimes Z)$
    3. $\ket{\beta_{10}}\bra{\beta_{10}} = \frac{1}{4}(I\otimes I - X\otimes X + Y \otimes Y + Z \otimes Z)$
    4. $\ket{\beta_{11}}\bra{\beta_{11}} = \frac{1}{4}(I\otimes I - X\otimes X - Y \otimes Y - Z \otimes Z)$
- Thus, a density operator for a two-qubit system that is diagonal wrt to the bell basis can be represented in terms of the Bell State using the expansion:

    $\rho = \sum_{i,j}c_{ij}\ket{\beta_{ij}}\bra{\beta_{ij}}$

    $= c_{00}\ket{\beta_{00}}\bra{\beta_{00}} + c_{01}\ket{\beta_{01}}\bra{\beta_{01}} + c_{10}\ket{\beta_{10}}\bra{\beta_{10}} + c_{11}\ket{\beta_{11}}\bra{\beta_{11}}$

- Such an operator is separable $iff$:

    $c_{00} \le \Large \frac{1}{2}$

- Illustration

    ![USING BELL STATES FOR DENSITY OPERATOR REPRESENTATION - figure 13](/assets/posts/quantum/quantum-entanglement-13.png)

    <u>**Sol.**</u>

    The given density operator can be rewritten as:

    $\rho = \frac{1}{4}\begin{pmatrix}\frac{1}{2} & 0 & 0 & \frac{1}{2} \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ \frac{1}{2} & 0 & 0 & \frac{1}{2} \end{pmatrix} + \frac{3}{4}\begin{pmatrix}0 & 0 & 0 & 0 \\ 0 & \frac{1}{2} & \frac{-1}{2} & 0 \\ 0 & \frac{-1}{2} & \frac{1}{2} & 0 \\ 0 & 0 & 0 & 0 \end{pmatrix}$

    $= \frac{1}{4}\ket{\beta_{00}}\bra{\beta_{00}}+ \frac{3}{4}\ket{\beta_{11}}\bra{\beta_{11}}$

    Thus, here

    $c_{00} = \frac{1}{4} \lt \frac{1}{2} \implies \small\textrm{given state is separable}$

```definition
term: Pauli representation
meaning: Expanding an operator using the identity and Pauli matrices or their tensor products as a basis.
```

```definition
term: Entanglement fidelity
meaning: A measure of how well a channel preserves a state together with its correlations to a reference system.
```

```definition
term: Local hidden variables
aliases:
  - hidden variables
meaning: Hypothetical underlying variables explaining measurement outcomes using only local settings and shared prior information.
```

```definition
term: Computational basis
aliases:
  - standard basis
  - canonical basis
meaning: The standard orthonormal basis labeled by bit strings, such as zero and one for a qubit.
global: true
```

```definition
term: Eigenstate
aliases:
  - eigenstates
meaning: A state represented by an eigenvector of an observable, with a definite value for that observable.
global: true
```

```definition
term: Bipartite system
aliases:
  - bi-partite system
  - bipartite
meaning: A composite system considered as two subsystems, often labeled A and B.
```

```definition
term: EPR
full: Einstein, Podolsky and Rosen
aliases:
  - Einstein Podolsky & Rosen
meaning: A thought experiment using entanglement to question whether quantum mechanics provides a complete description of physical reality.
global: true
```

```definition
term: Bell state
aliases:
  - Bell states
  - Bell basis
  - Bell pair
meaning: One of four maximally entangled two-qubit states forming an orthonormal basis.
global: true
```

```definition
term: Bell's theorem
aliases:
  - Bell’s theorem
  - Bell theorem
meaning: No local hidden-variable theory satisfying the usual independence assumptions reproduces all quantum correlations.
```

```definition
term: Bell inequality
aliases:
  - Bell's inequality
  - Bell’s inequality
  - Bell inequalities
meaning: A bound on correlations obeyed by local hidden-variable models that suitable quantum states and measurements can violate.
global: true
```

```definition
term: Hadamard gate
aliases:
  - Hadamard matrix
  - Hadamard
  - H-gate
  - Hadmard gate
meaning: A gate that maps computational basis states to equal superpositions with opposite relative signs.
global: true
```
