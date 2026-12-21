---
title: "Density Operator For Pure States"
date: 2025-12-04 21:40 +0530
description: "Projection, expectation values and time evolution in the density operator representation."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 4
---

```import-definitions
from: glossary
terms:
  - basis
  - commutator
  - completeness-relation
  - eigenvalue
  - expectation-value
  - hermitian-operator
  - hilbert-space
  - identity-matrix
  - matrix
  - measurement
  - normalized
  - operator
  - orthonormal-basis
  - outer-product
  - probability-distribution
  - quantum-computing
  - quantum-state
  - quantum-system
  - spectral-decomposition
  - subspace
  - time-evolution
  - trace
  - unitary-operator
  - vector
  - vector-space
```

## Projection Operator

- Defined by $P$, it is obtained by taking the outer product of a given state $\ket{\psi}$, i.e.

    $P = \ket{\psi}\bra{\psi}$

---

<u>**PROPERTIES**</u>

- A projection operator is Hermitian.

    $P = P^\dagger$

- If the state $\ket{\psi}$ (via which the operator $P$ is obtained) is ***normalized***, then the *projection operator* is equal to its own square:

    $P = P^2$

- Product of two commutative operators is also a projection operator, i.e. if,

     $P_1P_2 = P_2P_1$, then $P_1*P_2$ is also a projection operator.

- Given a vector space that has $n$ dimensions and a basis given by $\ket{1},\ket{2},\dots,\ket{n}$, the operator given by

    $P = \sum_{i=1}^{m}\ket{i}\bra{i}$,

    projects on to the subspace (of the $n$ dimensional space we just defined) spanned by the set $\ket{1}, \ket{2}, \dots \ket{m}$ .

---

<u>**REWRITING SPECTRAL DECOMPOSITION THEOREM**</u>

- Recalling the result of the ***spectral decomposition theorem***, any operator $A$ can be represented as follows in terms of its eigenvalues and (some) basis:

    $A = \sum_{i=1}^{n}a_i\ket{u_i}\bra{u_i}$

    *here, $a_i$ ****turn out to be the various **eigenvalues** of the operator & $\ket{u_i}$ represents the basis set.*

- The very same result, can now be rewritten in terms of projection operators:

    $A = \sum_{i=1}^{n}a_iP_i$ *, here* $P_i = \ket{u_i}\bra{u_i}$

- Further, since the basis states satisfy the ***completeness relation** (recall from the matrices and operators chapter)*, we have :

    $\sum_{i=1}^{n}\ket{u_i}\bra{u_i} = \sum_{i=1}^{n}P_i = I$

    *clearly,* $I$ *being the identity matrix*

- <u>Example</u>

    ![Projection Operator - figure 1](/assets/posts/quantum/density-operator-for-pure-states-01.png)

---

## Ensemble - Collection of Quantum Systems

- In most of the scenarios, while studying quantum computing we observe(study) a large number (say $N$) or collection of quantum systems (rather than a single) called an ***ensemble***.
- The ***members***(quantum systems) of this ***ensemble*** can themselves be found in ***one of two or more different quantum states***.

    ---

<u>**PROBABILITY DISTRIBUTION**</u>

Consider a 2D Hilbert space with a basis vector set $\{\ket{x}, \ket{y}\}$. Further, let’s construct $N$ quantum systems from this basis, where each system may exist in one of the two vector states *(normalized)*:

1. $\ket{a} = \alpha\ket{x} + \beta\ket{y}$          $\alpha^2 + \beta^2 = 1$
2. $\ket{b} = \gamma\ket{x} + \delta\ket{y}$            $\gamma^2 + \delta^2 = 1$

---

*TWO LEVELS OF PROBABILITY:*

→ *At the level of single quantum system:*

> Here, the probabilites are calculated via the ***Born Rule***, which states that *the probability of obatining a measurement is proportional to the square of its amplitude.*

Clearly, as studied previously:

- For a system in state $\ket{a}$, the probability of finding $\ket{x}$ on measurement is $|\alpha|^2$ and that of $\ket{y}$ is $|\beta|^2$.
- Similarly for a system in state $\ket{a}$, the probability of finding $\ket{x}$ on measurement is $|\gamma|^2$ and that of $\ket{y}$ is $|\delta|^2$.

---

→ *On the ensemble level:*

> Here, the probabilites are calculated in a ***classical manner*** as at the ***ensemble*** level we have a ***statistical mixture***.

Now, let’s assume that out of the $N$ systems we prepared, $n_a$ quantum systems have the state $\ket{a}$ and the remaining $n_b$ systems have the state $\ket{b}$.   ($n_a + n_b = N$). This gives us that the probability of finding a system in state:

- $\ket{a}$ in this ensemble = $\large\frac{n_a}{N}$
- $\ket{b}$ in this ensemble = $\large\frac{n_b}{N}$

---

## Density Operator

## **Introduction**

- For a single system, we already have ways to calculate the usual quantities, i.e. expectation values of operators, probabilities of obtaining measurement results on a state, etc.
- However, in case of an ***ensemble*** we are presented with not *one state *****but a *statistical mixture* of multiple states. In order to calculate the quantities such as expectation value & measurement results, we need to take in account the probability of existence of each state in the statistical mixture.
- Thus, arises the need of the ***Density Operator*** (denoted by **$\rho$**).

---

## Density Operator for a pure state

- A system with a definite state is said to be in a ***pure state***.
- Consider a system in the state $\ket{\psi}$ which can be expressed as follows in terms of its orthonormal basis $\ket{u_i}$ as follows:

    $\ket{\psi} = c_1\ket{u_1} + c_2\ket{u_2} + \dots + c_n\ket{u_n}$

    *let’s also recall the result* $\braket{u_i|\psi} = c_i$

    Further, as previously learnt, we know that the probability of finding the above system in a state $\ket{u_i}$ upon measurement is given by $|c_i|^2$.

- Density operator for a pure state $\ket{\psi}$ is denoted as $\rho$ and as given as:

    **$\rho = \ket{\psi}\bra{\psi}$**

---

## **Representing Expectation Value via Density Operator**

- Let’s say we have an operator $A$, which operates on a state $\ket{\psi}$. Then, its expectation values is given by:

    $\braket{A} = \braket{\psi|A|\psi}$

    *expanding* $\ket{\psi}$ *as defined earlier:*

    $\braket{A} = (c_1^*\bra{u_1} + c_2^*\bra{u_2} + \dots + c_n^*\bra{u_n})A(c_1\ket{u_1} + c_2\ket{u_2} + \dots + c_n\ket{u_n})$

  $= \sum_{k,l = 1}^{n}c_k^*c_l\braket{u_k|A|u_l}$

- *now, as defined previously* $c_i = \braket{u_i|\psi}$, we can rewrite the above statement:

  $= \sum_{k,l = 1}^{n}\braket{\psi|u_k}\braket{u_l|\psi}\braket{u_k|A|u_l}$

  $= \sum_{k,l = 1}^{n}\bra{u_l}(\ket{\psi}\bra{\psi})\ket{u_k}\braket{u_k|A|u_l}$

- *we, notice the Projection operator* $P = \ket{\psi}\bra{\psi}$ *sandwhiched in the above equation. Further, this also happens to be the <u>density operator</u>* $\rho$ *(as defined earlier), thus rewriting:*

    $\braket{A} = \sum_{k,l = 1}^{n}\bra{u_l}\rho\ket{u_k}\braket{u_k|A|u_l}$

  $= \sum_{l = 1}^{n}\bra{u_l}\rho\sum_{l = 1}^{n}\bigg(\ket{u_k}\braket{u_k|\bigg)A|u_l}$

- *again, by the completeness relation we have:* $\sum_{i=1}^{n}\ket{u_i}\bra{u_i} = I$*, thus*

  $= \sum_{l = 1}^{n}\bra{u_l}\rho A\ket{u_l}$

    *This, is nothing but the trace of the so formed matrix ! (recall from the matrices and operators chapter):*

  $\braket{A}=Tr(\rho A)$

---

## **Trace of a Density Operator is always 1**

Consider, the trace of the Density Operator:

$Tr(\rho) = \sum_j\braket{u_j|\rho|u_j}$    *—by definition*

$=\sum_j\braket{u_j|\psi}\braket{\psi|u_j}$

*let’s now recall the result* $\braket{u_i|\psi} = c_i$

$Tr(\rho) = \sum_jc_jc_j^* = \sum_j|c_j|^2 = 1$    *—by born rule*

---

- <u>ILLUSTRATION</u>

    ![Trace of a Density Operator is always 1 - figure 2](/assets/posts/quantum/density-operator-for-pure-states-02.png)

    ![Trace of a Density Operator is always 1 - figure 3](/assets/posts/quantum/density-operator-for-pure-states-03.png)

---

## **Matrix Representation of a Density Operator**

- Consider the following system with an orthonormal basis $\ket{u_i}$:

    $\ket{\psi} = c_1\ket{u_1} + c_2\ket{u_2} + \dots + c_n\ket{u_n}$

- *Density operator for this state, can then be written as:*

    **$\rho = \ket{\psi}\bra{\psi}$**

  $= \bigg(c_1\ket{u_1} + \dots + c_n\ket{u_n}\bigg)\bigg(c_1^*\bra{u_1} + \dots + c_n^*\bra{u_n}\bigg)$

  $= \sum_{i,j = 1}^{n}c_ic_j^*\ket{u_i}\bra{u_j}$

- *in other words:*

    $\rho_{ij} = c_ic_j^*\ket{u_i}\bra{u_j}$

    *which, can then be represented as follows in the form of a matrix:*

    $\rho = \left[\begin{matrix}c_0c_0^* & c_0c_1^* & \dots \\ c_1c_0^* & c_1c_1^* & \dots \\ \vdots & \vdots & \ddots\end{matrix}\right]$

- *we also have the following result due to an orthonormal basis:*

    $\braket{u_i|\rho|u_j} = \braket{u_i|\bigg(\sum_{i,j = 1}^{n}c_ic_j^*\ket{u_i}\bra{u_j}\bigg)|u_j} = c_ic_j^*$

- *thus, we obtain an alternate matrix representation of the density operator:*

    $\rho = \left[\begin{matrix}\braket{u_0|\rho|u_0} & \braket{u_0|\rho|u_1} & \dots \\ \braket{u_1|\rho|u_0} & \braket{u_1|\rho|u_1} & \dots \\ \vdots & \vdots & \ddots\end{matrix}\right]$

- <u>ILLUSTRATION</u>

    ![Matrix Representation of a Density Operator - figure 4](/assets/posts/quantum/density-operator-for-pure-states-04.png)

- Note that, in the above matrix representation of the density operator that, *the **diagonal elements** represent the probabilities of finding the given system in a particular state, i.e.*

    $Prob\big({\ket{\psi}= \ket{i}}\big)  = \braket{u_i|\rho|u_i}$

- On the other hand, the ***non-diagonal*** elements $\rho_{i,j} (i\ne j)$ (*called coherences*) represent the *(average of)* interference effects amongst different states ($u_i$ & $u_j$). *As a side note, a state with a density matrix with **non-zero non-diagonal** elements is **coherent** or has **some interference effects** (which isn’t the case for a statistical mixture). This method however solely cannot be used to determine whether a given state is pure or mixed.*

---

## **Time Evolution of the Density Operator**

- The Schrödinger equation is defined as follows *(will be discussed in detail in a later section)*:

    $i\hbar \large\frac{d}{dt}\small\ket{\psi} = H\ket{\psi}$                *hence,* $\large\frac{d}{dt}\small\ket{\psi} = \large\frac{H}{i\hbar}\small\ket{\psi}$

    ⇒  $(i\hbar \large\frac{d}{dt}\small\ket{\psi})^\dagger = (H\ket{\psi})^\dagger$

    ⇒ $-i\hbar\large\frac{d}{dt}\small\bra{\psi} = \bra{\psi}H^\dagger$

    *Since, $H = H^\dagger$, we can also write:*

    ⇒ $-i\hbar\large\frac{d}{dt}\small\bra{\psi} = \bra{\psi}H$        *hence,* $\large\frac{d}{dt}\small\bra{\psi} = \bra{\psi}\large\frac{H}{-i\hbar}\small$

- Now, let’s write the derivative of the density operator wrt to time:

    $\large\frac{d\rho}{dt} = \frac{d}{dt}\small(\ket{\psi}\bra{\psi})$

    *applying product derivative rule:*

    $\large=\bigg(\large\frac{d}{dt}\small\ket{\psi}\bigg)\bra{\psi}+\ket{\psi}\bigg(\large\frac{d}{dt}\small\bra{\psi}\bigg)$

    *substituting the derivative values as derived above, we get:*

    $\large=\bigg(\large\frac{H}{i\hbar}\small\ket{\psi}\bigg)\bra{\psi}+\ket{\psi}\bigg(\bra{\psi}\large\frac{H}{-i\hbar}\small\bigg)$

    $\large=\large\frac{H}{i\hbar}\small\rho-\rho\large\frac{H}{i\hbar}\small = \large\frac{1}{i\hbar}\small(H\rho - \rho H)$

    *Now, recall from the chapter Matrices & Operators the definition of commutator of two operators $A$ & $B$ defined as* $[A, B] = AB - BA$. *Hence, condensing the above result, we get:*

    $\large\frac{d\rho}{dt} = \large\frac{1}{i\hbar}\small[H, \rho]$  *—this result defines the time evolution of the density operator*

- For a closed(isolated) system, the time evolution of the density operator $\rho$ can also be written in terms of a unitary operator $U$, as follows:

    $\begin{matrix}\rho(t) = U\rho(t_0)U^\dagger & t_0=\small\textrm{initial time} & t = \small\textrm{a later time}\end{matrix}$

- Finally, looking at the denisty operator, we notice:
    - It is Hermitian, i.e.

        $\rho = \ket{\psi}\bra{\psi} = \rho^\dagger$

    - Further, in the case of a ***pure state***:

        $\rho^2 = (\ket{\psi}\bra{\psi})(\ket{\psi}\bra{\psi})$

      $=\ket{\psi}\braket{\psi|\psi}\bra{\psi}$

        *now, since $\ket{\psi}$ is in normalized form, hence $\braket{\psi|\psi} = 1$, thus giving:*

        $\rho^2=\ket{\psi}\bra{\psi} = \rho$

        ⇒ $Tr(\rho^2) = 1$

        **Note:** This is only applicable if the given state is **pure** & **not mixed.**

---

```definition
term: Amplitude
aliases:
  - amplitudes
  - probability amplitude
  - probability amplitudes
meaning: A complex coefficient whose squared magnitude gives an outcome probability in the chosen orthonormal basis.
global: true
```

```definition
term: Projection operator
aliases:
  - projection operators
  - projector
  - projectors
meaning: An orthogonal projector keeps the component in a specified subspace and removes the orthogonal component.
global: true
```

```definition
term: Pure state
aliases:
  - pure states
meaning: A state describable by a single normalized vector, or equivalently a rank-one density matrix.
global: true
```

```definition
term: Mixed state
aliases:
  - mixed states
  - statistical mixture
meaning: A statistical mixture that cannot be represented by a single pure state vector.
global: true
```

```definition
term: Ensemble
aliases:
  - ensembles
meaning: A set of possible state preparations together with their respective probabilities.
global: true
```

```definition
term: Density operator
aliases:
  - density operators
  - density matrix
  - density matrices
meaning: A positive operator with unit trace that encodes measurement statistics for pure or mixed states.
global: true
```

```definition
term: Born rule
aliases:
  - Born's rule
meaning: The probability of a measurement outcome is given by the expectation of its measurement effect, or a squared amplitude for a basis measurement.
global: true
```

```definition
term: Interference
aliases:
  - quantum interference
meaning: The addition of amplitudes, which can enhance or suppress an outcome depending on relative phase.
global: true
```
