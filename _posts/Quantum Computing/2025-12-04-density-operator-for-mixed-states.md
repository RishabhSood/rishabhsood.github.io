---
title: "Density Operator for Mixed States"
date: 2025-12-04 21:40 +0530
description: "Representing statistical ensembles, computing probabilities and recognizing a maximally mixed state."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 6
---

```import-definitions
from: glossary
terms:
  - basis
  - complex-conjugate
  - density-operator
  - eigenvalue
  - ensemble
  - expectation-value
  - hermitian-operator
  - inner-product
  - matrix
  - mixed-state
  - normalized
  - operator
  - orthonormal-basis
  - positive-operator
  - projection-operator
  - pure-state
  - scalar
  - spectral-decomposition
  - state-vector
  - trace
```

> Previously, we studied in detail how density operator works for definite states. Now, we look for a way to describe an ***ensemble** (A system which is a statistical mixture of states)* via the density operator.

## Constructing Density Operator for an Ensemble

- The following steps are followed in order to construct a density matrix describing an ***ensemble***:
    1. Construct density operator for each individual state that can be found in the ***ensemble***.
    2. Weight it by the probability of finding that state in the ensemble.
    3. Sum up the possibilities.
- Consider an ***ensemble*** with $n$ possible states $\ket{\psi_i}$ each with probability $p_i$ *(where* $i\in n$). Further, as studied earlier, density operator for each state $\ket{\psi_i}$ is given by:

    $\rho_i = \ket{\psi_i}\bra{\psi_i}$

    Then, density operator for the ensemble if given by:

    $\rho = \sum_{i=1}^{n}p_i\ket{\psi_i}\bra{\psi_i}$

## Key Properties of A Density Operator

An operator $\rho$ is a density operator iff it satisfies the following three requirements:

1. $\rho = \rho^\dagger$   ***-(hermitian)***
2. $Tr(\rho) = 1$
    - Proof that $Tr(\rho) = 1$ (for Mixed State)

        *Recall the following properties of trace:*

        - $Tr(aA) = aTr(A)$      *(a - scalar, A - operator)*
        - $Tr(\ket{\phi}\bra{\psi}) = Tr(\braket{\phi | \psi})$
        - $Tr(A + B) = Tr(A) + Tr(B)$

        Then,

        $Tr(\rho) = Tr(\sum_{i=1}^{n}p_i\ket{\psi_i}\bra{\psi_i})$

      $=\sum_{i=1}^{n}p_iTr(\ket{\psi_i}\bra{\psi_i})$

        *assuming that the states are normalized:*

      $= \sum_{i=1}^{n}p_i\braket{\psi_i | \psi_i} = \sum_{i=1}^{n}p_i = 1$

3. $\rho$ is a ***positive operator*** : $\braket{u|\rho|u} \ge 0$ for any state vector $\ket{u}$.

    *(Recall that an operator is positive if and only if it is Hermitian and has non-negative eigenvalues.)*

    - Proof that $\rho$ is a ***positive operator***

        $\braket{u|\rho|u} = \sum_{i=1}^{n}p_i\bra{u}(\ket{\phi_i}\bra{\phi_i})\ket{u}$

      $= \sum_{i=1}^{n}p_i|\braket{u|\phi_i}|^2$

        *recall that, as the conjugate the result of an inner product is the inner product itself, thus* $|\braket{u|\phi_i}|^2 \ge 0$*, further as all probabilities* $0<p_i<1$, thus:

        $\braket{u|\rho|u} \ge 0$       *for any arbitrary state vector* $\ket{u}$

    - Diagonal Representation of Denisty Operator

        *We already know that a positive operator is Hermitian, and hence the Density operator can be represented as follows in terms of its eigenvalues $\lambda_i \ge 0$ & orthonormal basis $\ket{u_i}$ (spectral decomposition):*

        $\rho = \sum_i\lambda_i\ket{u_i}\bra{u_i}$

Additional Points to be noted:

1. $Tr(\rho^2) = 1$      ———(***For Pure State***)

    $Tr(\rho^2) < 1$      ———(***For Mixed State***)

    - Proof that, $Tr(\rho^2) < 1$ for a mixed state**:**

        Basics:

        - *We remember from earlier that* $Tr(\rho) = 1$*, hence by definition:*

            $Tr(\rho) = \sum\braket{u_i|\rho|u_i} = \sum\bra{u_i} (\lambda_i\ket{u_i}\bra{u_i})\ket{u_i} = \sum_i \lambda_i = 1$

            ⇒ $\sum_i \lambda_i = 1$      *— equation (i)*

        - *now, since we know that* $\lambda_i \ge 0$*, hence we get:*

            $0 < \lambda_i < 1$    ⇒   $0 < \lambda_i^2 \le \lambda_i < 1$ *, following up from equation (i):*

            ⇒ $\sum_i \lambda_i^2 < 1$      *— equation (ii)*

        Calculating:

        - *As we just learnt, a density operator can be represented in terms of its orthonormal basis $\ket{u_i}$ & eigen values $\lambda_i$, as follows:*

            $\rho = \sum_i\lambda_i\ket{u_i}\bra{u_i}$

            ⇒ $\rho^2 = (\sum_{j}\lambda_j\ket{u_j}\bra{u_j})(\sum_k\lambda_k\ket{u_k}\bra{u_k})$

        - *Then, the trace of* $\rho^2$ *can be written as follows:*

            $Tr(\rho^2) = \sum_i(\bra{u_i}\rho^2\ket{u_i})$

            $=\sum_i\bra{u_i}\bigg((\sum_{j}\lambda_j\ket{u_j}\bra{u_j})(\sum_k\lambda_k\ket{u_k}\bra{u_k})\bigg)\ket{u_i}$

          $=\sum_{i,j,k}\lambda_j\lambda_k\braket{u_i|u_j}\braket{u_j|u_k}\braket{u_k|u_i}$

            *further, from a previous chapter we remember the following fact for an orthornomal basis:*

            $\braket{u_i|u_j} = \left\{\begin{matrix}0 & (i \ne j) \\ 1 & (i = j)\end{matrix}\right.$

            *Thus, in order to remove all 0 causing terms, we end up with the fact that* $i=j=k$*, hence:*

            $Tr(\rho^2) = \sum_{i}(\lambda_i)^2$ *, plugging in the result obtained from equation (ii):*

            $Tr(\rho^2) < 1$

2. Density operator for a Mixed State is ***not*** a projection operator (unlike pure state).
- <u>**Illustration**</u>

    ![Key Properties of A Density Operator - figure 1](/assets/posts/quantum/density-operator-for-mixed-states-01.png)

    ![Key Properties of A Density Operator - figure 2](/assets/posts/quantum/density-operator-for-mixed-states-02.png)

    ![Key Properties of A Density Operator - figure 3](/assets/posts/quantum/density-operator-for-mixed-states-03.png)

    - Alternative Method for Positive operator check (by finding eigenvalues of $\rho$):

        $\rho - \lambda I = \left(\begin{matrix}sin^2(\theta) - \lambda & e^{-i\phi}sin(\theta)cos(\theta) \\  e^{i\phi}sin(\theta)cos(\theta) & cos^2(\theta) - \lambda\end{matrix}\right)$

        ⇒ $|\rho - \lambda I| = \lambda^2 - \lambda$

        *for, finding eigen values, we then equate the above equation to 0:*

        $\lambda^2 - \lambda = 0$

        ⇒ $\begin{matrix}\lambda_1 = 1 & \lambda_2 = 0\end{matrix}$

        *hence, as both the eigenvalues are* $\ge 0$ *& we’ve already verified the operator to be hermitian:*

        The operator is positive by definition.

### Expectation Value of a Statistical Mixture

The expectation value of a statistical mixture (*ensemble*) is the same as that of ***pure state***, i.e.:

$\braket{A} = Tr(\rho A)$

## Probability of Finding an Element of the Ensemble in a Given State

Consider the matrix representation of the density operator (representing an ***ensemble***)

$\rho = \left(\begin{matrix} \braket{0|\rho|0} & \braket{0|\rho|1} \\ \braket{1|\rho|0} & \braket{1|\rho|1} \end{matrix}\right)$

Then, the probability that the system is found in state:

- $P_{\ket{0}} = \braket{0 | \rho | 0}$
- $P_{\ket{1}} = \braket{1 | \rho | 1}$

i.e., in the same fashion as in the case of a pure state.

- **Ilustration**

    ![Probability of Finding an Element of the Ensemble in a Given State - figure 4](/assets/posts/quantum/density-operator-for-mixed-states-04.png)

    ![Probability of Finding an Element of the Ensemble in a Given State - figure 5](/assets/posts/quantum/density-operator-for-mixed-states-05.png)

## Completely Mixed State

- A system is said to exist in a ***completely mixed state***, if the probability of finding the system (ensemble) in all of its $n$ states is the same, i.e. $\large \frac{1}{n}$.
- Further, for such a system it is found that the density operator is a constant multiple of the indentity matrix:

    $\rho = \frac{1}{n} I$

    *now, since* $I^2 = I$, we have $\rho^2 = \frac{1}{n^2}I$*. Furthermore, it’s a simple fact that for an n-dimensional Idenity matrix* $Tr(I) = n$*. Hence, giving us:*

    $Tr(\rho^2) = Tr\bigg(\frac{1}{n^2}I\bigg)=\frac{1}{n^2}Tr(I) = \large\frac{1}{n}$

- From the result just obtained, we can also now write the bounds for the Trace of the squared density operator:

    *as an ensemble requires minimum 2 states of existence and max $\infin$, hence:*

    $Tr(\rho^2) < \large\frac{1}{2}$      *——(for a completely mixed state)*

    *& from earlier:*

    $Tr(\rho^2) = 1$       *——(for a pure state)*

```definition
term: Completely mixed state
aliases:
  - maximally mixed state
meaning: The identity operator divided by the dimension, giving equal probabilities in every orthonormal basis.
```
