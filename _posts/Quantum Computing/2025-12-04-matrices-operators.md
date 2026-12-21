---
title: "Matrices & Operators"
date: 2025-12-04 21:40 +0530
description: "How operators act on states, their matrix representations, eigenvectors, spectra and commutators."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 2
---

```import-definitions
from: glossary
terms:
  - basis
  - bra
  - complex-conjugate
  - complex-number
  - diagonal-matrix
  - eigenvalue
  - eigenvector
  - hermitian-conjugate
  - hermitian-operator
  - hilbert-space
  - inner-product
  - ket
  - linearly-independent
  - matrix
  - normalization
  - operator
  - orthogonal
  - orthonormal-basis
  - qubit
  - spectral-decomposition
  - standard-deviation
  - trace
  - transpose
  - unitary-operator
  - vector
  - vector-space
  - zero-vector
```

## Operator

- A mathematical rule that can be applied to a function to transform it into another function. One such example is the derivative operator ($\frac{d}{dx}$), which transforms functions.
- This idea can further be extended to vector space, where an operator $\hat{A}$ is a mathematical rule that transforms one ***ket*** $\ket{\psi}$ into another $\ket{\phi}$ (or one ***bra*** into another):

    $\hat{A}\ket{\psi} = \ket{\phi}$

- <u>***Linear***</u> : An operator is said to be linear, if the following relationship holds:

    $\hat{A}(\alpha\ket{\psi_1} + \beta\ket{\psi_2}) = \alpha(\hat{A}\ket{\psi_1}) + \beta(\hat{A}\ket{\psi_2})$

- <u>***Zero Operator***</u> : Transforms a vector into the zero vector:

    $\hat{0}\ket{\psi} = 0$

- <u>***Identity Operator***</u> : Leaves the vector unchanged:

    $\hat{I}\ket{\psi} = \ket{\psi}$

## Observables

- Things we measure in order to characterize the quantum state of a particle. These include : *position, momentum, angular momentum & energy*.
- An important postulate of quantum theory states that there is an operator that corresponds to each ovservable physical state.

## The Pauli Operators

- Operators can act on qubits (which are simply kets/state vectors in a 2D vector space).
- There are in total <u>**4 Pauli Operators**</u>, which are denoted by:
    - $\sigma_0, \sigma_1, \sigma_2, \sigma_3$

    The following two notation sets are used time to time:

    - $\sigma_0, \sigma_x, \sigma_y, \sigma_z$
    - $I,X,Y,Z$
1. <u>***The Identity Operator $(\sigma_0 = I)$***</u>

    $\sigma_0\ket{0} = \ket{0}$,              $\sigma_0\ket{1} = \ket{1}$

2. <u>***The Not Operator $(\sigma_1 = \sigma_X = X)$***</u>

    $\sigma_X\ket{0} = \ket{1}$,              $\sigma_X\ket{1} = \ket{0}$

3. <u>**$*(\sigma_2 = \sigma_Y = Y)*$**</u>

    $\sigma_Y\ket{0} = i\ket{1}$,         $\sigma_Y\ket{1} = -i\ket{0}$

4. <u>**$*(\sigma_3 = \sigma_Z = Z)*$**</u>

    $\sigma_Z\ket{0} = \ket{0}$,              $\sigma_Z\ket{1} = -\ket{1}$

## Outer Products

- The outer product of a ket $\ket{\psi}$ and a bra $\bra{\phi}$ is written as:

    $\ket{\psi}\bra{\phi}$

- This quantity is generally used as an operator. For example, let’s apply the above outer product as an operator on $\ket{\chi}$.

    $(\ket{\psi}\bra{\phi})\ket{\chi}$ = $(\braket{\phi|\chi})\ket{\psi}$

    here, the number $\braket{\phi|\chi}$ is called the *constant of proportionality*.

- Examples:
    - Z Operator

        ![Outer Products - figure 1](/assets/posts/quantum/matrices-operators-01.png)

        ![Outer Products - figure 2](/assets/posts/quantum/matrices-operators-02.png)

        ![Outer Products - figure 3](/assets/posts/quantum/matrices-operators-03.png)

    - Identity Operator

        ![Outer Products - figure 4](/assets/posts/quantum/matrices-operators-04.png)

        $\hat{A}\ket{\psi} = (\ket{0}\bra{0}+\ket{1}\bra{1})(\alpha\ket{0}+\beta\ket{1})$

        $=\alpha(\ket{0}\braket{0|0}+\ket{1}\braket{1|0})+\beta(\ket{0}\braket{0|1}+\ket{1}\braket{1|1})$

        $=\alpha\ket{0} + \beta\ket{1}$

        This operator, hence mapped $\ket{0}$→$\ket{0}$ & $\ket{1}$→$\ket{1}$.

## The Completeness/Closure Relation

- The completeness/closure relation states that given a basis set $\{\ket{u_i}\}$ in $n$ dimensions, the identity operation can be written as:

    $\sum_{i=1}^{n}\ket{u_i}\bra{u_i} = \hat{I}$

- This relation is useful in manipulating expressions. For example, assume a given inner product:

    $\braket{u_i|\psi} = c_i$

    we, then can write:

    $\ket{\psi} = \hat{I}\ket{\psi} = (\sum_{i=1}^{n}\ket{u_i}\bra{u_i})\ket{\psi}$

    $= \sum_{i=1}^{n}\ket{u_i}\braket{u_i|\psi}=\sum_{i=1}^{n}c_i\ket{u_i}$

## Representation of Operators via Matrices

- In an n-dimensional vector space, operators are represented by $n*n$ matrices.
- If the action of an operator $\hat{A}$ is know on a basis set $\{\ket{u_i}\}$, then we can find the matrix elements of the opertator using the closure relation:

    $\hat{A} = \hat{I}\hat{A}\hat{I} = (\sum_i\ket{u_i}\bra{u_i})\hat{A}(\sum_j\ket{u_j}\bra{u_j})$

    $=\sum_{i,j}\bra{u_i}(\hat{A}\ket{u_j})\ket{u_i}\bra{u_j}$

- The quantity $\bra{u_i}(\hat{A}\ket{u_j}) = A_{ij}$ is a number that represents the matrix element of the operator $\hat{A}$ located at row $i$ and column $j$.

    ![Representation of Operators via Matrices - figure 5](/assets/posts/quantum/matrices-operators-05.png)

- It is important to note that the matrix representation of an operator is written with respect to a certain basis (and changes if a different basis is used).
- ***Unitary Transformations*** are used to switch between different matrix represnations of the operator (wrt to different basis). *(to be defined later)*
- As, we’ll be working mostly in the two-dimensional Hilbert space $\mathbb{C}^2$ where qubits live. Consider any operator in this space:

    $A = \begin{pmatrix}a & b \\ c & d \end{pmatrix}$

    The same, will be represented as follows in the computation basis:

    $A = \begin{pmatrix}\bra{0}A\ket{0} & \bra{0}A\ket{1} \\ \bra{1}A\ket{0} & \bra{1}A\ket{1} \end{pmatrix}$

## Outer Product & Matrix Representations

- Consider the following two ***qubits***:

    $\ket{\psi} = \begin{pmatrix} a \\ b \end{pmatrix}$,  $\ket{\phi} = \begin{pmatrix} c \\ d \end{pmatrix}$

- Here, how the two possible outer products of these two can be calculated:

    $\ket{\psi}\bra{\phi} = \begin{pmatrix} a \\ b \end{pmatrix}\begin{pmatrix}c^{*}& d^{*}\end{pmatrix} = \begin{pmatrix} ac^{*} & ad^{*} \\ bc^{*} & bd^{*} \end{pmatrix}$

    $\ket{\phi}\bra{\psi} = \begin{pmatrix} c \\ d \end{pmatrix}\begin{pmatrix}a^{*}& b^{*}\end{pmatrix} = \begin{pmatrix} ca^{*} & cb^{*} \\ da^{*} & db^{*} \end{pmatrix}$

## The Pauli Matrices

<u>**DERIVATIONS**</u>

![The Pauli Matrices - figure 6](/assets/posts/quantum/matrices-operators-06.png)

<u>**SUMMARY**</u>

> Refer back to representation of operators via matrices in case of confusion.

$\sigma_0 = I = \begin{pmatrix}1 & 0 \\ 0 & 1 \end{pmatrix} = 1*\ket{0}\bra{0} + 1*\ket{1}\bra{1}$

$\sigma_1 = \sigma_X = X = \begin{pmatrix}0 & 1 \\ 1 & 0 \end{pmatrix} = 1*\ket{0}\bra{1} + 1*\ket{1}\bra{0}$

$\sigma_2 = \sigma_Y = Y = \begin{pmatrix}0 & -i \\ i & 0 \end{pmatrix} = -i*\ket{0}\bra{1} + i\ket{1}\bra{0}$

$\sigma_3 = \sigma_Z = Z = \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix} = 1*\ket{0}\bra{0} - 1*\ket{1}\bra{1}$

<u>**CONFIRMING THE DERIVED RESULTS**</u>

![The Pauli Matrices - figure 7](/assets/posts/quantum/matrices-operators-07.png)

![The Pauli Matrices - figure 8](/assets/posts/quantum/matrices-operators-08.png)

![The Pauli Matrices - figure 9](/assets/posts/quantum/matrices-operators-09.png)

## Hermitian, Unitary & Normal Operators

<u>**HERMITIAN ADJOINT**</u>

- In order to compute the **Hermitian adjoint** of any expression, the following steps are taken:
    1. All constants are converted to their complex conjugates.
    2. All *kets* are changed to *bras* and vice-versa.
    3. Operators are replaced by their adjoints.
    4. Order is reversed when faced with a product of operators.
- The above steps can be summarized by the following equations:

    ![Hermitian, Unitary & Normal Operators - figure 10](/assets/posts/quantum/matrices-operators-10.png)

    ![Hermitian, Unitary & Normal Operators - figure 11](/assets/posts/quantum/matrices-operators-11.png)

    > **Note:**
    >
    > if $\hat{A} = \ket{\phi}\bra{\psi}$
    >
    > then,
    >
    > $\hat{A}^\dagger = \ket{\psi}\bra{\phi}$

- We can quickly calculate the **Hermitian Adjoint** of an operator in two steps:
    1. Compute transpose of the operator matrix.
    2. Calculate complex conjugate of each element.

    ![Hermitian, Unitary & Normal Operators - figure 12](/assets/posts/quantum/matrices-operators-12.png)

- <u>**Example**</u>

    ![Hermitian, Unitary & Normal Operators - figure 13](/assets/posts/quantum/matrices-operators-13.png)

    Alternatively, representing operator $\hat{A}$ as a matrix:

    $\hat{A} = \begin{pmatrix}0 & 2 \\ -i & 0 \end{pmatrix}$   ⇒ $\hat{A}^\dagger = \begin{pmatrix}0 & i \\ 2 & 0 \end{pmatrix} = 2\ket{1}\bra{0} + i\ket{0}\bra{1}$

<u>**HERMITIAN OPERATOR**</u>

- An operator $\hat{A}$ is said to be *Hermitian* if

    $\hat{A} = \hat{A}^\dagger$

- The *Pauli Operators* are *Hermitian Operators*.
    1. $\sigma_0 = \begin{pmatrix}1 & 0 \\ 0 & 1 \end{pmatrix}$ ⇒ $\sigma_0^\dagger = \begin{pmatrix}1 & 0 \\ 0 & 1 \end{pmatrix} = \sigma_0$
    2. $\sigma_X =  \begin{pmatrix}0 & 1 \\ 1 & 0 \end{pmatrix}$ ⇒ $\sigma_X^\dagger = \begin{pmatrix}0 & 1 \\ 1 & 0 \end{pmatrix} = \sigma_X$
    3. $\sigma_Y =  \begin{pmatrix}0 & -i \\ i & 0 \end{pmatrix}$ ⇒ $\sigma_Y^\dagger = \begin{pmatrix}0 & -i \\ i & 0 \end{pmatrix} = \sigma_Y$
    4. $\sigma_Z = \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix}$ ⇒ $\sigma_Z^\dagger = \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix} = \sigma_Z$
- It is generally noted that all Hermitian Operators have **Real** elements in their main diagonal *(and, for the rest $A[i][j] = A[j][i]^{*}$)*.
- In ***Quantum Mechanics***, ***Operators*** representing ***Physical Observables*** are noted to be ***Hermitian***.

<u>**UNITARY OPERATOR**</u>

- An Operator $\hat{A}$ is said to be Unitary if its adjoint and inverse are the same:

    $\hat{A}^{\dagger} = \hat{A}^{-1}$, in other words:

    $\hat{A}\hat{A}^{\dagger}=\hat{A}^{\dagger}\hat{A} = \hat{I}$

- These are important, as they describe the time evolution of a ***Quantum State***.

<u>**NORMAL OPERATOR**</u>

- An Operator $\hat{A}$ is said to be normal, if:

    $\hat{A}\hat{A}^{\dagger}=\hat{A}^{\dagger}\hat{A}$

- It is noted that, both ***Hermitian*** & ***Unitary*** Operators are ***Normal Operators*** too.

## EigenValues & EigenVectors

- A vector $\ket{\psi}$ is said to be an *eigenvector* of an operator $\hat{A}$ if the following equation is satisfied, (here $\lambda \in \mathbb{C}$):

    $\hat{A}\ket{\psi}=\lambda\ket{\psi}$

- The number $\lambda$ mentioned above is called an *eigenvector* of the operator $\hat{A}$.
- An *eigenvalue* is said to be *degenerate* if, there are two or more *linearly independent eigenvectors* with the *same eigenvalue*.
- It is quite common in Quantum Mechanics to find *eigenvectors* & *eigenvalues* of a given operator.

---

<u>**THE CHARACTERISTIC EQUATION**</u>

- The Characteristic Equation for an operator $\hat{A}$ is found by solving:

    $det|\hat{A} - \lambda I| = 0$

    *Here,*

    $I$ is the identity matrix & $\lambda$ is the uknown variable (i.e. possible eigenvalues).

- As, we remember from high school maths, determinant of a $2\times2$ matrix is given as follows:

    $det|A| = det\begin{vmatrix}a & b \\ c & d \end{vmatrix} = ad - bc$

- <u>**Example:**</u>

    ![EigenValues & EigenVectors - figure 14](/assets/posts/quantum/matrices-operators-14.png)

---

<u>**STEPS TO OBTAIN EIGENVALUES & VECTORS**</u>

1. Solve the characteristic equation to find the *eigenvalues*.
2. For each *eigenvalue* $\lambda$, use the *eigenvalue* equation to generate realtions among the components of the given *eigenvector* $\ket{\psi} = \begin{pmatrix}a \\ b\end{pmatrix}$.
3. Use the normalization condition *(Additional condition that must be satisfied in Quantum Mechanics)*  $|a|^2 + |b|^2 = 1$ to find the value of the components.
- <u>EXAMPLE</u>

    ![EigenValues & EigenVectors - figure 15](/assets/posts/quantum/matrices-operators-15.png)

    ![EigenValues & EigenVectors - figure 16](/assets/posts/quantum/matrices-operators-16.png)

---

<u>**PROPERTIES OF VARIOUS OPERATORS**</u>

1. HERMITIAN OPERATOR
    - *Eigenvalues* $\in \mathbb{R}$
    - *Eigenvectors* corresponding to different *eigenvalues* are **orthognal** to each other.
    - The *Eigenvectors*, also constitute an orthonormal basis set for the given vector space.
2. UNITARY OPERATOR
    - *Eigenvalues* are complex numbers with modulus 1.
    - A unitary operator with nondegenerate *eigenvalues* has *mutually orthogonal eigenvectors*.

---

## Spectral Decomposition

- An operator $\hat{A}$ (which belongs to a vector space $\mathbb{V}$) can be represented as a diagonal matrix (has elements only on the main diagonal) with respect to some *basis* of that vector space.
- In other words, if the operator $\hat{A}$ satisfies this result for some basis $\ket{u_i}$, then we can write:

    $\hat{A} = \sum_{i=1}^{n}a_i\ket{u_i}\bra{u_i} = \begin{pmatrix} a_1 & 0 & 0&\dots \\ 0 & a_1 & 0 & \dots \\ 0 & 0 & a_2 & \dots \\ \vdots&\vdots&\vdots&\ddots\end{pmatrix}$

    Here, **$a_i(i\in (1,n))$** turns out to be the various **eigenvalues** of the operator.

- <u>**Example:**</u>

    ![Spectral Decomposition - figure 17](/assets/posts/quantum/matrices-operators-17.png)

    <u>First, let’s find the eigenvalues:</u>

    $|A - \lambda I| = 0$

    ⇒ $\begin{vmatrix} -\lambda & 0 & i \\ 0 & 1-\lambda & 0 \\ -i & 0 & -\lambda \end{vmatrix} = 0$

    ⇒ $-\lambda((1-\lambda)(-\lambda)) + i((1-\lambda)(i)) = 0$

    ⇒ $-\lambda^3 +\lambda^2 + \lambda -1 = 0$

    ⇒ $(\lambda^2 - 1)(1-\lambda) = 0$

    <u>Hence, we get the following 3 eigenvalues:</u>

    $\lambda = -1, 1, 1$

    <u>Assume, the corresponding eigenvectors to be:</u>

    $\ket{u_1}, \ket{u_2}, \ket{u_3}$

    <u>Further, also notice that:</u>

    $A^\dagger = \begin{pmatrix}0 & 0 & i \\ 0 & 1 & 0 \\ -i & 0 & 0\end{pmatrix} = A$

    ⇒ A is a hermitian operator

    ⇒ Its eigenvectors form an orthonormal basis.

    ⇒ $\ket{u_1}, \ket{u_2}, \ket{u_3}$ form an orthonormal basis.

    <u>Hence,</u>

    <u>We, get the following result following spectral decomposition theorem:</u>

    $A = -\ket{u_1}\bra{u_1} + \ket{u_2}\bra{u_2} + \ket{u_3}\bra{u_3}$

---

## The Trace of an Operator

- Defined as the sum of diagonal elements of a given matrix. For example

    $A = \begin{pmatrix} a & b \\ c & d\end{pmatrix}$,   $Tr(A) = a + d$

    $B = \begin{pmatrix} a & b & c \\ d & e & f \\ g & h & i\end{pmatrix}$,   $Tr(B) = a + e + i$

- Further, if an operator is written as an outer product instead of a matrix, then we can find its trace as follows:

    $Tr(A) = \sum_{i=1}^{n}\bra{u_i}A\ket{u_i}$

    > Note: It is always easier to convert such notation to a matrix and simply sum up the diagonal elements.

---

<u>**IMPORTANT PROPERITES**</u>

- The trace is *cyclic*, meaning that

    $Tr(ABC) = Tr(CAB) = Tr(BCA)$

- Trace of an *outer product* is the *inner product*

    $Tr(\ket{\phi}\bra{\psi}) = \braket{\psi|\phi}$, from this, it follows:

    - $Tr(A\ket{\phi}\bra{\psi}) = \bra{\psi}A\ket{\phi}$

        ![The Trace of an Operator - figure 18](/assets/posts/quantum/matrices-operators-18.png)

- The *trace* is *basis independent*. Given two basis $\ket{u_i}$ & $\ket{v_i}$ for some hilbert space, we have:

    $Tr(A) = \sum_{i=1}^n\bra{u_i}A\ket{u_i} = \sum_{i=1}^n\bra{v_i}A\ket{v_i}$

- *Trace* of an operator is simply equal to the sum of its *eigenvalues*.
- Finally, *Trace* is linear, giving:

    $Tr(\alpha A) = \alpha Tr(A)$

    $Tr(A + B) = Tr(A) + Tr(B)$

---

## Expectation Value of an Operator

This value represents average of the results obtained by measuring an operator $\hat{A}$ on a given quantum state $\ket{\psi}$ multiple times. Expectation value of an operator $\hat{A}$ is written as $\braket{\hat{A}}$ and given by:

$\braket{\hat{A}} = \bra{\psi}\hat{A}\ket{\psi}$

---

<u>**ILLUSTRATIONS**</u>

- ***Example 1:***

    ![Expectation Value of an Operator - figure 19](/assets/posts/quantum/matrices-operators-19.png)

    ![Expectation Value of an Operator - figure 20](/assets/posts/quantum/matrices-operators-20.png)

- ***Example 2:***

    ![Expectation Value of an Operator - figure 21](/assets/posts/quantum/matrices-operators-21.png)

    ![Expectation Value of an Operator - figure 22](/assets/posts/quantum/matrices-operators-22.png)

---

<u>**STANDARD DEVIATION / UNCERTAINITY**</u>

Standard deviation/uncertaininty of an operator $\hat{A}$ is given by:

 $\Delta \hat{A} = \sqrt{\braket{\hat{A}^2} - \braket{\hat{A}}^2}$

---

<u>**UNITARY TRANSFORMATIONS**</u>

These transformations are used to trasform the matrix representation of an operator in one basis to another basis. For example, consider a two dimensional vector space $\mathbb{C}^2$, the change of basis matrix from a basis $\ket{u_i}$ to a basis $\ket{v_i}$ is given by:

$U = \begin{pmatrix}\braket{v_1|u_1} & \braket{v_1|u_2} \\ \braket{v_2|u_1} & \braket{v_2|u_2} \end{pmatrix}$

This can now be used to transform a state vector $\ket{\psi}$ given in the $\ket{u_i}$ basis in terms of a new $\ket{v_i}$ basis as:

$\ket{\psi’} = U\ket{\psi}$

Further, given an operator $A$ in terms of the $\ket{u_i}$ basis, we can write it in the terms of $\ket{v_i}$ basis as follows:

$A’ = UAU^\dagger$

- Illustration

    ![Expectation Value of an Operator - figure 23](/assets/posts/quantum/matrices-operators-23.png)

    ![Expectation Value of an Operator - figure 24](/assets/posts/quantum/matrices-operators-24.png)

---

<u>**POSITIVE OPERATOR**</u>

For a given vector space $\mathbb{C}^n$, an operator $A$ is said to be *positive semidefinite* if:

$\bra{\psi}A\ket{\psi} \ge 0$       $\forall\ket{\psi}\in\mathbb{C}^n$

---

## Commutator Algebra

- The *commutator* of two operators $A$ & $B$ is defined as:

    $[A, B] = AB - BA$

- Two operators are said to commute when:

    $[A, B] = 0$   ⇒  $AB = BA$

    This implies that ordering is interchangable for two operators which commute.

- Two operators which do not *commute* are said to be *incompatible*.
- <u>Properties of commutator:</u>
    - Antisymmetric:

        $[A, B] = -[B, A]$

    - Linear:

        $[A, B + C] = [A, B] + [A, C]$

    - Distributibity:

        $[A, BC] = [A, B]C + B[A, C]$

---

## The Heisenberg Uncertainity Principle

- For two operators $A$ and $B$ it can be shown that:

    $\Delta A \Delta B \ge \frac{1}{2}|\braket{[A, B]}|$

    *here,*

    $\begin{array}{ll}\Delta A = \sqrt{\braket{A^2} - \braket{A}^2} & \Delta B = \sqrt{\braket{B^2} - \braket{B}^2} \\ \\ \braket{A^2} = \bra{\psi}A^2\ket{\psi} = \bra{\psi} (A(A\ket{\psi})) \\ \\\braket{B^2} = \bra{\psi}B^2\ket{\psi} = \bra{\psi} (B(B\ket{\psi})) \\ \\\braket{[A, B]} = \bra{\psi}(AB - BA)\ket{\psi} \end{array}$

- The above result shows that there is a limit to the precision with which we can know the values of two *incompatible observables simultaneously*. If one reduces uncertainity in $A$, then unceratinity in $B$ increases.
- An example of such a relation in Quantum Mechanics is the Heisenberg Unceratininty Principle, which states that:

    $\Delta x \Delta p \ge \large \frac{\hbar}{2}$

    *here,*

    $\begin{array}{ll}\Delta x = \small \textrm{unceratinity in position} & \Delta y = \small \textrm{unceratinity in momentum} \\ \hbar = \small \textrm{planck’s constant}\end{array}$

---

```definition
term: Identity matrix
meaning: A square matrix with ones on the diagonal and zeros elsewhere; multiplying by it leaves a compatible matrix unchanged.
global: true
```

```definition
term: Quantum mechanics
meaning: The physical theory describing systems through states, observables, probability amplitudes and rules for their evolution.
global: true
```

```definition
term: Change of basis
meaning: Reexpressing the same vectors or operators using coordinates from a different basis.
```

```definition
term: Degenerate
aliases:
  - degeneracy
meaning: An eigenvalue is degenerate when more than one linearly independent eigenvector has that eigenvalue.
global: true
```

```definition
term: Quantum state
aliases:
  - quantum states
meaning: A mathematical description that determines probabilities for the possible outcomes of measurements on a system.
global: true
```

```definition
term: State vector
aliases:
  - state vectors
meaning: A unit vector representing a pure quantum state, up to a common phase.
global: true
```

```definition
term: Outer product
aliases:
  - outer products
meaning: A ket multiplied by a bra to produce an operator. The operator maps inputs onto the ket's direction.
global: true
```

```definition
term: Characteristic equation
meaning: The equation obtained by setting the determinant of a matrix minus a scalar times the identity to zero.
```

```definition
term: Determinant
aliases:
  - determinants
meaning: A scalar associated with a square matrix. It vanishes precisely when the matrix is singular.
```

```definition
term: Observable
aliases:
  - observables
  - observable quantity
  - observable quantities
meaning: A measurable quantity represented in the usual finite-dimensional formulation by a Hermitian operator.
global: true
```

```definition
term: Normal operator
aliases:
  - normal operators
  - normal matrix
meaning: An operator that commutes with its adjoint and is unitarily diagonalizable in finite dimensions.
```

```definition
term: Positive operator
aliases:
  - positive operators
  - positive semidefinite
meaning: A Hermitian operator whose expectation is nonnegative for every state.
global: true
```

```definition
term: Identity operator
meaning: The transformation that leaves every vector unchanged.
global: true
```

```definition
term: Zero operator
meaning: The linear operator mapping every vector to the zero vector.
```

```definition
term: Pauli matrices
aliases:
  - Pauli operators
  - Pauli matrix
  - Pauli operator
meaning: Three two-dimensional Hermitian unitary matrices, X, Y and Z, used to represent qubit operations and spin observables.
global: true
```

```definition
term: Completeness relation
aliases:
  - closure relation
meaning: For a complete orthonormal basis, the sum of its one-dimensional projectors equals the identity.
global: true
```

```definition
term: Expectation value
aliases:
  - expectation values
meaning: The probability-weighted average of measurement results over identically prepared systems.
global: true
```

```definition
term: Commutator
aliases:
  - commutators
meaning: The difference between applying two operators in one order and applying them in reverse order.
global: true
```

```definition
term: Heisenberg uncertainty principle
aliases:
  - Heisenberg uncertainity principle
  - uncertainty principle
meaning: The spreads of measurement outcomes for two observables obey a lower bound determined by their commutator.
```

```definition
term: Time evolution
meaning: The change of a state over time. In a closed system it is described by a unitary transformation.
global: true
```
