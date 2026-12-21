---
title: "Quantum Measurement Theory"
date: 2025-12-04 21:40 +0530
description: "How to distinguish states and calculate the probabilities and outcomes of projective measurements."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 7
---

```import-definitions
from: glossary
terms:
  - basis
  - born-rule
  - completeness-relation
  - degenerate
  - density-operator
  - eigenvalue
  - eigenvector
  - expectation-value
  - hilbert-space
  - inner-product
  - linearly-independent
  - measurement
  - normalized
  - observable
  - operator
  - orthogonal
  - outer-product
  - projection-operator
  - pure-state
  - quantum-state
  - quantum-system
  - qubit
  - spectral-decomposition
  - superposition
  - tensor-product
  - time-evolution
  - trace
  - unitary-operator
  - vector
```

> ***Quite unlike system in classical mechanics, measuring a quantum mechanical system alters its state in an irreversible way.***

## Distiniguishing Quantum States & Measurement

- Consider the general qubit:

    $\ket{\psi} = \alpha\ket{0} + \beta\ket{1}$

    *upon measurement, this qubit will be forced into either of the following two situations:*

    $\begin{matrix}\ket{\psi} \rarr \ket{0} & \ket{\psi} \rarr \ket{1}\end{matrix}$

    *hence, making the qubit loose its orignal state and making it impossible to determine the orignal values of* $\alpha$ *&* $\beta$.

<u>**OPEN SYSTEMS**</u>

- Measurement of a quantum system involves some type of *interaction/coupling* with a ***measurement device***/***larger environment** known as the **ancilla** (the measurement device is considered a part of the larger environment to which the quantum system belongs).* A ***system*** *coupled* to an ***environment*** is known as an ***open system.***

<u>**CLOSED SYSTEMS**</u>

- Let’s recall a few facts we previously studied:
    1. Time evolution of a closed(*physically isolated*) Quantum System is governed by the Schrödinger equation:

        $i\hbar \large\frac{d}{dt}\small\ket{\psi(t)} = H\ket{\psi(t)}$

    2. We then, derived the equation, giving us the state of the quantum system as a function of time:

        $\small{\ket{\psi(t)}} = \large e^{\frac{-iHt}{\hbar}}\small\ket{\psi(0)}$

        *here, we then defined the Unitary **evolution operator**:*

        $U = \large e^{-i(\frac{Ht}{\hbar})}$

    3. Finally, in the chapter “Density Operator for Pure States”, we defined the quantum system in terms of the density operator:

        $\rho_t = U\rho_oU^\dagger$

- ***Time-evolution of a quantum system (Dynamics) is <u>trace-preserving</u>***, i.e. if the system is initially described by some density operator $\rho_0$ with $Tr(\rho_0)=1$, then after the system has evolved to a final state described by $\rho_t$, then $Tr(\rho_t) = 1$.
- ***Measurement***, *unlike time evolution is described by <u>**trace-decreasing**</u> quantum operations.* A quantum operation involving measurement is described by a measurement operator (denoted as $M_m$), transforms a density operator according to the equation:

    $\rho’ = M_m\rho M_m^\dagger$           *where, $Tr(\rho’) \le 1$*

## Projective Measurements

- <u>***Projection Operators***</u> help describe mutually exclusive possibilities in quantum measurement theory. Example of such possibilities are:
    1. Ground & Excited state for an atom.
    2. Position of a particle (x1 or x2).
    3. State of a qubit $\ket{0}$ & $\ket{1}$.
- Let’s recall some important properties of the Projection Operator $P$:
    1. $P = P^\dagger$
    2. $P^2 = P$
    3. Product of two commutative operators is also a projection operator, i.e. if,

        $P_1P_2 = P_2P_1$, then $P_1*P_2$ is also a projection operator.

Now, let’s establish a few facts:

1. Two projection operators $P_1$ & $P_2$ are ***orthogonal*** if their product is zero. That is, for every state $\ket{\psi}$ $P_1$ & $P_2$ are orthogonal if

    $P_1P_2\ket{\psi} = 0$

2. A set of mutually exclusive measurement results corresponds to a set of orthogonal projection operators that act on the state space of the system. A complete set of orthogonal projection operators is one for which

    $\sum_i P_i = I$

3. Every complete set of orthogonal projectors specifies a measurement that can be realized (at least one of the possible measurement results must be true ). The number of projection operators ($m$) is $\le$ dimension of the hilbert space that defines the system $d$, i.e.:

    $m \le d$

    for a qubit $\ket{\psi} = \alpha \ket{0} + \beta \ket{1}$, the projection operators corresponding to the mutually exclusive results $\ket{0}$ & $\ket{1}$ are:

    $\begin{matrix}P_0 = \ket{0}\bra{0} & P_1 = \ket{1}\bra{1} \end{matrix}$

4. A given set of projection operators $\{P_1, P_2, P_3, \dots\}$ is said to be ***mutually orthogonal*** if:

    $P_iP_j = \delta_{ij}P_i$, where $\delta_{ij} = \left\{\begin{matrix}0, & \textrm{i != j} \\ 1, & \textrm{i = j}\end{matrix}\right.$

5. Sum of two or more projection operators is a projection operator ***iff*** they are mutually orthogonal.

**Probability of finding the *ith* outcome on measurement**

Let, the dimension of the system be $n$, and consider a set of mutually orthogonal projection operators $\{P_1, P_2, P_3 \dots P_n\}$. Given, that the system is prepared in state $\ket{\psi}$, the probability of finding the ith outcome when a measurement is made, is given by:

$Pr(i) = |P_i\ket{\psi}|^2 = (P_i\ket{\psi})^\dagger(P_i\ket{\psi}) = \braket{\psi | P_i^2 | \psi} = \braket{\psi | P_i | \psi}$

*recalling the fact that, t*race of an *outer product* is the *inner product, we have:*

⇒ $Pr(i) = \braket{\psi | P_i | \psi} = Tr(P_i\ket{\psi}\bra{\psi})$

**THE BORN RULE**

- Next, consider an observable set of projection operators, denoted by $A$. Let, the eigenvectors of $A$ be denoted by $\ket{u_i}$ each with eigenvalue $a_i$. Then, by ***Spectral Decomposition Theorem***:

    $A = \sum_{i=1}^{n}a_i\ket{u_i}\bra{u_i} = \sum_{i=1}^{n}a_iP_i$

    *here, the projection operator corresponding to outcome* $a_i$ *is given by:*

    $P_i=\ket{u_i}\bra{u_i}$

- Now, as we earlier defined in the <u>**closure/completeness relation**</u> , given a state of the system $\ket{\psi}$,  *we can expand this state in terms of the eigen vectors of* $A$ *as:*

    $\ket{\psi} = \sum_i(\braket{u_i|\psi})\ket{u_i} = \sum_ic_i\ket{u_i}$

    Thus, here actual probability for obtaining measurement result $a_i$, when the system is in the state $\ket{\psi}$ is given by:

    $Pr(i) = \left\{\begin{matrix}|\braket{u_i|\psi}|^2 & \textrm{if } \psi \textrm{ is normalized} \\\\ \large\frac{|\braket{u_i|\psi}|^2}{\braket{\psi|\psi}} & \textrm{otherwise}\end{matrix}\right.$

    This result is often called the ***Born Rule***.

- Further, if an eigenvalue is degenerate (i.e. there exist two or more *linearly independent eigenvectors* with the *same eigenvalue*.), then the probability is found by summing over all $m$ eigenvectors corresponding to that eigenvalue:

    $Pr(i) = \left\{\begin{matrix}\sum_{j=1}^{m}|\braket{u_j|\psi}|^2 & \textrm{if } \psi \textrm{ is normalized} \\\\ \large\frac{\sum_{j=1}^{m}|\braket{u_j|\psi}|^2}{\braket{\psi|\psi}} & \textrm{otherwise}\end{matrix}\right.$

**STATE OF THE SYSTEM POST MEASUREMENT**

- The state of the system post measurement no longer remains in a superposition of the basis states. It collapses to the basis state corresponding to the obtained measurement result. The state of the system post measurement $\ket{\psi’}$, is given by:

    $\ket{\psi} \xrightarrow{\text{measure}}\ket{\psi’} = \large\frac{P_i\ket{\psi}}{\sqrt{\braket{\psi|P_i|\psi}}}$

    *The presence of the factor* $\braket{\psi|P_i|\psi}$ *in the denominator is to ensure that* $\ket{\psi'}$ *is **normalized**.*

**EXPECTATION VALUE (AVERAGE ENERGY) OF OBSERVABLE $A$ GIVEN STATE $\ket{\psi}$**

- $\braket{A} = \sum_ia_i\braket{\psi|P_i|\psi}$

**SOLVED EXAMPLES**

- Example 1

    ![Projective Measurements - figure 1](/assets/posts/quantum/quantum-measurement-theory-01.png)

    ![Projective Measurements - figure 2](/assets/posts/quantum/quantum-measurement-theory-02.png)

    ![Projective Measurements - figure 3](/assets/posts/quantum/quantum-measurement-theory-03.png)

- Example 2

    ![Projective Measurements - figure 4](/assets/posts/quantum/quantum-measurement-theory-04.png)

    ![Projective Measurements - figure 5](/assets/posts/quantum/quantum-measurement-theory-05.png)

**RECALLING TENSOR PRODUCTS & MEASUREMENT ON COMPOSITE SYSTEMS**

Let’s the recall the following property:

- Consider, $\ket{\phi_i} \in H_1$ & $\ket{\chi_i} \in H_2$

    further, let $A$ & $B$ be two operators that act on vectors belonging to hilbert space $H_1$ & $H_2$ respectively.

- Then, for a vector $\ket{\psi_1} \in H =H_1 \otimes H_2$, we can define an operator $A \otimes B$, such that:

    $(A \otimes B)\ket{\psi_i} = (A \otimes B)(\ket{\phi_i} \otimes \ket{\chi_i}) = (A\ket{\phi})\otimes(B\ket{\chi})$

Using this concept, we’ll solve a few examples now:

- <u>*General Examples:*</u>

    ![Projective Measurements - figure 6](/assets/posts/quantum/quantum-measurement-theory-06.png)

- <u>*Measurement on composite Systems Example:*</u>

    ![Projective Measurements - figure 7](/assets/posts/quantum/quantum-measurement-theory-07.png)

    ![Projective Measurements - figure 8](/assets/posts/quantum/quantum-measurement-theory-08.png)

    ![Projective Measurements - figure 9](/assets/posts/quantum/quantum-measurement-theory-09.png)

**Follow slide 17 on lms for solved examples.**

**GHZ STATE**

- Before defining this state, let’s quickly revisit some concepts:
    - $\ket{0} = \left[\begin{matrix}1 \\ 0 \end{matrix}\right]$       and       $\ket{1} = \left[\begin{matrix}0 \\ 1 \end{matrix}\right]$
    - Further:

        $H\ket{0} = \ket{+} = \frac{1}{\sqrt{2}}\left[\begin{matrix}1 \\ 1 \end{matrix}\right]$

        $H\ket{1} = \ket{-} = \frac{1}{\sqrt{2}}\left[\begin{matrix}1 \\ -1 \end{matrix}\right]$

    - Which gives us the following facts:

        $\ket{+} + \ket{-} = \sqrt{2}\ket{0}$       and        $\ket{+} - \ket{-} = \sqrt{2}\ket{1}$

        ⇒ $\ket{0} = \frac{1}{\sqrt{2}}\bigg(\ket{+} + \ket{-}\bigg)$     and        $\ket{1} = \frac{1}{\sqrt{2}}\bigg(\ket{+} - \ket{-}\bigg)$

- The following three qubit state is defined as the <u>***GHZ state***</u>:

    $\ket{GHZ} = \large\frac{\ket{000} + \ket{111}}{\sqrt{2}}$

- *ILLUSTRATIONS*

    Follow the examples in Slide 17 on LMS

```definition
term: Projective measurement
aliases:
  - projective measurements
meaning: A measurement described by mutually orthogonal projectors that sum to the identity.
```

```definition
term: Measurement operator
aliases:
  - measurement operators
meaning: An operator whose action on a state specifies an outcome probability and a conditional post-measurement state.
```

```definition
term: Ancilla
aliases:
  - ancilla qubit
meaning: An auxiliary quantum system introduced to help implement a transformation or measurement.
```

```definition
term: Open system
aliases:
  - open systems
meaning: A system that can exchange information or energy with its environment.
```

```definition
term: Closed system
aliases:
  - closed systems
meaning: A system modeled without interaction with an external environment.
```
