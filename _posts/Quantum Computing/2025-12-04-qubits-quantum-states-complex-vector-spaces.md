---
title: "Qubits, Quantum States & Complex Vector Spaces"
date: 2025-12-04 21:40 +0530
description: "From a single qubit to complex vector spaces, inner products, orthonormal bases and tensor products."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 1
---

```import-definitions
from: glossary
terms:
  - column-vector
  - dot-product
  - linear-transformation
  - matrix
  - matrix-multiplication
  - row-vector
  - scalar
  - vector
```

> In an analogous manner, we define a basic unit of information to be used in quantum computation called the qubit (quantum bit).

<u>**Miscellaneous Definitions:**</u>

> **Trace of a square matrix** A, denoted tr, is defined to be the sum of elements on the main diagonal of A. The trace is only defined for a square matrix. It can be proved that the trace of a matrix is the sum of its eigenvalues.

## Qubit

- An object enclosed in the notation $\ket{}$ can be called a *state* / *vector* or a *ket*. Such a representation of vectors (including inner products and bras, which we learn about in this chapter) follows from the Dirac Notation.

    ### **STATES**

    - Can be present in one of two states $\ket{0}$ & $\ket{1}$, similar to a bit.
    - However, it can also exist in a superposition state (linear combination) of the two.
    - This, can be represented as follows ($\ket{\psi}$ being the superposition state).

        $\ket{\psi} = \alpha\ket{0} + \beta\ket{1}$

        - $\alpha$ & $\beta$ being complex numbers. ($z^{*}$ = conjugate of $z$)
        - $|\alpha|^2 = (\alpha)(\alpha^{*})$ : Probability of finding $\ket{\psi}$ in state $\ket{0}$.
        - $|\beta|^2 = (\beta)(\beta^{*})$ : Probability of finding $\ket{\psi}$ in state $\ket{1}$.
        - If, $|\alpha|^2 + |\beta|^2 = 1$ (i.e. the probability sum equals 1), the qubit is said to be normalized.
    - On measurement, however a qubit falls back to one of the two states : $\ket{0}$ & $\ket{1}$.
    - Illustration:

        ![STATES - figure 1](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-01.png)

        ![STATES - figure 2](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-02.png)

## Vector Spaces

---

- <u>**OPERATIONS & AXIOMS**</u>

    A vector space $V$ is a non-empty set of *vectors* ($u$, $v$ etc.) **for which the following operations are defined:**

    1. <u>**Addition**</u>: Sum of two vectors in the vector space belong to the vector space: $w = u + v$, then $w \in V$.

        ![Vector Spaces - figure 3](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-03.png)

    2. <u>**Scalar Multiplication**</u>: Multiplication of a vector $u$ by a scalar $\alpha$ results in a vector which belongs to the same vector space : $\alpha u \in V$.

        ![Vector Spaces - figure 4](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-04.png)

    - Axioms:
        1. <u>Associativity of addition</u> :

            $(u + v) + w = u + (v + w)$

        2. <u>Commutativity of addition</u>:

            $u + v = v + u$

        3. <u>Zero Vector</u> :

            For any vector $u \in V$, there exists a vector $0 \in V$, that satisfies:

            $u + 0 = 0 + u = u$

        4. <u>Additive Inverse</u> :

            For any vector $u \in V$, there exists a vector $-u \in V$, that satisfies:

            $u + (-u) = (-u) + u = 0$

    - A brief summary of the stated facts (as referered from Ch 2 of Quantum computing for computer Scientists):

        ![Vector Spaces - figure 5](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-05.png)

---

- <u>**REPRESENTATION & DEFINITIONS**</u>
    - A vector space of interest in Quantum Computing is $\mathbb{C}^n$, which represents a vector space of “$n$-tuples” of complex numbers ($\ket{a} , \ket{b}, \ket{c}$ ...). These n-dimensional column vectors are represented as follows:

        $\ket{a} = \begin{pmatrix} a_1 \\ a_2 \\ \vdots \\ a_n \end{pmatrix}$

    - Using this notation, the qubit : $\ket{\psi} = \alpha\ket{0} + \beta\ket{1}$, can be represented as a column vector, by putting the coefficient of $\ket{0}$ in the first row and of $\ket{1}$ in the second row:

        $\ket{\psi} = \begin{pmatrix} \alpha \\ \beta \end{pmatrix}$

    - **Complex Subspace**

        > $\mathbb{V}$ is a complex subspace of $\mathbb{V}^{'}$if  $\mathbb{V} \sub \mathbb{V}^{’}$ & $\mathbb{V}$ is closed under:
        >
        > - addition
        > - scalar multiplication
        >
        > This implicity implies closure under inverse and $0 \in \mathbb{V}$.

    - **Linear Map**

        > A ***linear map*** from $\mathbb{V}$ to $\mathbb{V}^’$ is a function $f$: $\mathbb{V} → \mathbb{V}^’$ such that for all $V, V_1, V_2 \in \mathbb{V}$, and $c \in \mathbb{C}$:
        >
        > - $f$ respects addition: $f(V_1 + V_2) = f(V_1) + f(V_2)$
        > - $f$ respects scalar multiplication: $f(c.V) = c.f(V)$

    - **Isomorphic**

        > Two complex vector spaces $\mathbb{V}$ & $\mathbb{V^’}$ are isomorphic if there is one-to-one and onto linear map $f: \mathbb{V} → \mathbb{V}^’$.

        Illustration:

        ![Vector Spaces - figure 6](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-06.png)

        ![Vector Spaces - figure 7](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-07.png)

---

- <u>**MATRIX OPERATIONS**</u>
    - For two matrices, $A, B \in \mathbb{C}^{m*n}$ (i.e. all $m \times n$ complex matrices):
        - <u>**Addition**</u> :

            $(A + B)[j, k] = A[j, k] + B[j, k]$

        - <u>**Inverse**</u> :

            $(-A)[j, k] = -(A[j, k])$

        - <u>**Scalar multiplication**</u> (here, $c \in \mathbb{C}$):

            $(c.A)[j,k] = c \times A[j,k]$

        - <u>**Matrix Multiplication** :</u>

            Given $A$ in $\mathbb{C}^{m*n}$ and $B$ in $\mathbb{C}^{n*p}$, we construct $A \star B$ in $\mathbb{C}^{m*p}$ as:

            $(A \star B)[j, k] = \sum_{h = 0}^{n-1} (A[j, h] \times B[h, k])$

            We further, define $I_n$ as an $n \times n$ matrix with all diagonal entries 1 and rest 0.

            For all A, B & C in $\mathbb{C}^{n \times n}$:

            ![Vector Spaces - figure 8](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-08.png)

            > <u>***Note***</u> : Matrix multiplication is not Commutative !

        - The following three operations (generally applied when $m = n$) map from $\mathbb{C}^{m*n} → \mathbb{C}^{n*m}$
            - **Transpose** (denoted by $T$) :

                $A^T[j,k] = A[k,j]$

                ![Vector Spaces - figure 9](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-09.png)

            - **Conjugate** (denoted by a bar):

                $\bar{A}[j,k] = \overline{A[j,k]}$

                ![Vector Spaces - figure 10](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-10.png)

            - **Adjoint / Dagger** (denoted by $\dagger$)

                $A^{\dagger}[j, k] = \overline{A[k, j]}$

                ![Vector Spaces - figure 11](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-11.png)

---

## **Linear Combination of Vectors**

For a set of complex coefficients $\alpha_{i}$ and a set of vectors $\ket{v_{i}}$, a linear combination is given by:

$\alpha_{1}\ket{v_{1}} + \alpha_{1}\ket{v_{1}} + \dots + \alpha_{n}\ket{v_{n}} = \sum_{i=1}^{n}\alpha_{i}\ket{v_{i}}$

A set of vectors $\{\ket{v_{i}}\}$ is said to *span* a given *vector space* $V$, if $\ket{v_{1}}, \ket{v_{2}} \dots \ket{v_{n}}$ can be used to represent any vector $\ket{u} \in V$. Consider, the following example for a vector space $\mathbb{C}^3$:

![Linear Combination of Vectors - figure 12](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-12.png)

![Linear Combination of Vectors - figure 13](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-13.png)

On inspection, one might notice the qubit $\ket{\psi} = \alpha\ket{0} + \beta\ket{1}$, can be represented as:

![Linear Combination of Vectors - figure 14](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-14.png)

hence, giving us:

**$\ket{0} = \begin{pmatrix} 1 \\ 0 \end{pmatrix}$ & $\ket{1} = \begin{pmatrix} 0 \\ 1 \end{pmatrix}$**

---

- <u>**LINEAR INDEPENDENCE**</u>

    If, $\alpha_{1}\ket{v_{1}} + \alpha_{1}\ket{v_{1}} + \dots + \alpha_{n}\ket{v_{n}} = 0$, and at least one of $\alpha_{i} \ne 0$, we say that the set $\{\ket{v_{i}}\}$ is linearly dependent.

    <u>Example:</u>

    ![Linear Combination of Vectors - figure 15](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-15.png)

    <u>Sol.</u>

    Assume, $\ket{c} = \alpha\ket{a} + \beta\ket{b}$. This, gives us the following two equations:

    1. $\beta = \alpha - 5$
    2. $2\alpha + \beta = 4$, Hence giving us:

    $3\ket{a} - 2\ket{b} + \ket{c} = 0$. Which proves that $\ket{c}, \ket{a}, \ket{b}$ are linearly dependent.

---

- <u>**UNIQUENESS OF A SPANNING SET**</u>
    - A ***spanning set*** of vectors for a given space $V$is ***not unique***. An example of representing the qubit $(\ket{\psi})$ as a seperate spanning set, shall help establish this fact:

        $\ket{\psi} = \begin{pmatrix} \alpha \\ \beta \end{pmatrix}$ =

        $=\begin{pmatrix} \alpha \\ 0 \end{pmatrix} + \begin{pmatrix} 0\\ \beta \end{pmatrix} = \frac{1}{2}\begin{pmatrix} \alpha + \alpha \\ \alpha - \alpha \end{pmatrix} + \frac{1}{2}\begin{pmatrix} \beta - \beta\\ \beta + \beta\end{pmatrix}$

        $=\frac{1}{2}\begin{pmatrix} \alpha \\ \alpha \end{pmatrix} + \frac{1}{2}\begin{pmatrix} \alpha\\ -\alpha \end{pmatrix} + \frac{1}{2}\begin{pmatrix} \beta \\ \beta \end{pmatrix} - \frac{1}{2}\begin{pmatrix} \beta\\ - \beta\end{pmatrix}$

        $=\frac{\alpha + \beta}{2}\begin{pmatrix} 1 \\ 1 \end{pmatrix} + \frac{\alpha - \beta}{2}\begin{pmatrix} 1 \\ -1 \end{pmatrix} = \frac{\alpha + \beta}{2}\ket{u_{1}} + \frac{\alpha - \beta}{2}\ket{u_{2}}$

        As, we notice the qubit $(\ket{\psi})$ can be represented both via the $\ket{0} \& \ket{1}$ basis, as shown earlier, and also via the $\ket{u_1} \& \ket{u_2}$ basis as shown.

    - There, also exists another basis set (will be used in later chapters):

        $\ket{+} = \large\frac{1}{\sqrt{2}}\small\begin{pmatrix}1 \\ 1\end{pmatrix}$    $\ket{-} = \large\frac{1}{\sqrt{2}}\small\begin{pmatrix}1 \\ -1\end{pmatrix}$

    - For every vector space, all possible basis/spanning sets have the same number of vectors (i.e. equal to the dimension of the complex vector space).
    - Any two complex vector space with the **same dimensions** are **isomorphic**. (i.e. for each $n$ there is essentialy only one complex vector space that is of dimension $n:\mathbb{C}^n$.) Examples:

        ![Linear Combination of Vectors - figure 16](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-16.png)

---

- <u>**CANONICAL / STANDARD SPANNING SETS**</u>
    - Although multiple spanning sets / basis may exist for a given vector space, but some are easier to work with. Hence, some standard (cannonical) basis have been established:
    - Examples:

    ![Linear Combination of Vectors - figure 17](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-17.png)

    ![Linear Combination of Vectors - figure 18](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-18.png)

    ![Linear Combination of Vectors - figure 19](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-19.png)

---

- <u>**BASE TRANSITION**</u>

    Sometime however, calculation may be easier in noncanonical basis. Say, for a given vector space $\mathbb{V}$ we have two basis, namely $B$ (canonical) & $D$ (noncanonical). Further, say a vector $V \in \mathbb{V}$ is represented in basis $B$ & $D$ with coefficients $V_B = [\vdots]$ & $V_D = [\vdots]$. Then, for changing basis from $B$ to $D$ or vice-versa, we have the matrix $M_{D ← B}$, such that:

    $V_D = M_{D ← B} \star V_B$

    ![Linear Combination of Vectors - figure 20](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-20.png)

    ![Linear Combination of Vectors - figure 21](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-21.png)

---

## Hermitian Conjugate

For, a given vector $\ket{u}$, we define $\bra{u}$ as its dual (or bra corresponding to ket). This, dual vector is obtained by calculating the ***hermitian conjugate*** of the vector. This, is represented in mathematical terms as follows:

$(\ket{u})^\dagger = \bra{u}$

Assuming ***ket*** as a column vector, following are the steps for calculating it’s ***bra*** (or dual):

1. Write the components of the vector as a row of numbers.
2. Take the complex conjugate of each element and arange them in a row vector.

Essentially, giving us:

![Hermitian Conjugate - figure 22](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-22.png)

---

## Inner Products

- A generalization of the dot product, which takes two vectors from $\mathbb{C}^n$ and maps them to a complex number.  (dot product : $a . b = |a|.|b|.cos\theta$)
- ***Inner product*** between two vectors $\ket{u}, \ket{v}$ is denoted as **$\braket{u|v}$**. More formally:

    ![Inner Products - figure 23](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-23.png)

- A **complex inner product space** is a (complex) vector space along with (including) an inner product.
    - Mathematically, given a (complex) vector space $\mathbb{V}$, its *inner product space* is defined as $\{\mathbb{V}, \braket{|}\}$.
    - **Hilbert Space**

        ![Inner Products - figure 24](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-24.png)

- Using the dual vector (as, we learned above), the inner product boils down to the following:

    ![Inner Products - figure 25](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-25.png)

---

<u>**RELATED DEFINTIONS**</u>

- **Orthognal Vectors** : Two vectors with inner product 0 are orthognal to one another, i.e.  **$\braket{u|v} = 0$.**
- **Length / Norm** of a Vector : $||u|| = \sqrt{\braket{u|u}}$
    - Formal Defintion:

        ![Inner Products - figure 26](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-26.png)

    - Properties:

        ![Inner Products - figure 27](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-27.png)

    - Distance Function:

        For every complex inner product space ($\mathbb{V}, \braket{|}$), we can define a function:

        $d(,) : \mathbb{V} \times \mathbb{V} → \mathbb{R}$

        or

        $d(V_1, V_2) = |V_1 - V_2| = \sqrt{\braket{V_1 - V_2 | V_1 - V_2}}$

        ![Inner Products - figure 28](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-28.png)

    - Clearly, norm is a real number, and hence for any vector $\ket{u}$, we have:

        $\braket{u | u} \ge 0$ , (equality holding only when $\ket{u} = 0$.

- **Normalized Vector** : A vector is said to be normalized, if its norm (its square) = 1, i.e.

    $\braket{u|u} = 1$.

    In case, the inner product of the vector with itself leads to a value different from 1, it (the vector) can be normalzied simply by dividing the vector by its norm, i.e.

    $\ket{\tilde{u}} = \frac{\ket{u}}{||u||}$, is normalized.

- **Orthonormality** : A set is said to be orthonormal, if all of its vectors are normalized and the elements are orthognal wrt each other. Mathematically:

    $\forall(\ket{u}, \ket{v}) \in \{\ket{v_{i}}\}$ :

    1. $\braket{u|v} = \braket{v|u} = 0$
    2. $\braket{u|u} = \braket{v|v} = 1$

    Let’s now check orthonormality of the two sets used to represent a qubit:

    - Clearly, the set $\{\ket{0}, \ket{1}\}$ is orthonormal, as:

        $\braket{0|0} = \braket{1|1} = 1$          and          $\braket{0|1} = \braket{1|0} = 0$

    - However, for the set:

        ![Inner Products - figure 29](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-29.png)

        eventhough orthogonality persists:

        ![Inner Products - figure 30](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-30.png)

        normality doesn’t:

        $||u_1|| = ||u_2|| = \sqrt{2}$

        we normalize the abover 2 vectors, to get:

        $\ket{\tilde{u_1}} = \frac{\ket{u_1}}{||u_1||} = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 \\ 1 \end{pmatrix}$ & $\ket{\tilde{u_2}} = \frac{\ket{u_2}}{||u_2||} = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 \\ -1 \end{pmatrix}$.

        Hence, these converted vectors are now both orthognal and normal ⇒ orthonormality. By convention, we denote these as $\ket{+} \& \ket{-}$.

        ![Inner Products - figure 31](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-31.png)

---

<u>**MISCELLANEOUS PROPERTIES**</u>

- The conjugate of the resultant complex number of an inner product, satisfies: **$\braket{u|v}^* = \braket{v|u}$**.
- Further, the following *linear* and *anti-linear* relations hold, on inner products over linear combination / superposition of vectors:
    - $\braket{u|\alpha v + \beta w} = \alpha \braket{u|v} + \beta \braket{u|w}$
    - $\braket{\alpha u + \beta v | w} = \alpha^* \braket{u|w} + \beta^* \braket{v|w}$

---

- **ILLUSTRATIONS**

    ![Inner Products - figure 32](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-32.png)

    ![Inner Products - figure 33](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-33.png)

    ![Inner Products - figure 34](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-34.png)

    ![Inner Products - figure 35](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-35.png)

    ![Inner Products - figure 36](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-36.png)

---

## GRAM-SCHMIDT ORTHOGONALIZATION

- An orthogonal span/basis can be produced from an arbitrary span/basis by application of the *Gram-Schmidt Orthogonalization* process:
    1. Given $\ket{v_i} = \{\ket{v_1}, \ket{v_2} \dots \ket{v_n}\}$, a basis for and inner product space V, an orthognal basis $\ket{w_i}$ can be generated as follows:

        $\ket{w_1} = \ket{v_1}$

        $\ket{w_2} = \ket{v_2} - \frac{\braket{w_1|v_2}}{\braket{w_1|w_1}}\ket{w_1}$

        $\vdots$

        $\ket{w_n} = \ket{v_n} - \frac{\braket{w_1|v_n}}{\braket{w_1|w_1}}\ket{w_1} - \frac{\braket{w_2|v_n}}{\braket{w_2|w_2}}\ket{w_2} - \dots -\frac{\braket{w_{n-1}|v_n}}{\braket{w_{n-1}|w_{n-1}}}\ket{w_{n-1}}$

       $= \ket{v_n} - \sum_{i=1}^{n-1}\frac{\braket{w_i|v_n}}{\braket{w_i|w_i}}\ket{w_i}$

- An orthonormal span/basis can be similarly constructed only by adding the additional step of normalizing each vector generated by the Gram-Schmidt Orthogonalization process. Mathematically, orthonormal basis are defined as:

    ![GRAM-SCHMIDT ORTHOGONALIZATION - figure 37](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-37.png)

---

- **ILLUSTRATIONS**

    ![GRAM-SCHMIDT ORTHOGONALIZATION - figure 38](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-38.png)

    ![GRAM-SCHMIDT ORTHOGONALIZATION - figure 39](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-39.png)

    ![GRAM-SCHMIDT ORTHOGONALIZATION - figure 40](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-40.png)

    ![GRAM-SCHMIDT ORTHOGONALIZATION - figure 41](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-41.png)

---

### CAUCHY-SCHWARTZ INEQUALITY

> $|\braket{\psi | \phi}|^2 \le \braket{\psi|\psi}\braket{\phi|\phi}$

---

### TRIANGLE INEQUALITY

> $\sqrt{\braket{\psi + \phi | \psi + \phi}} \le \sqrt{\braket{\psi|\psi}} + \sqrt{\braket{\phi|\phi}}$

- THESE TOPICS ARE RE-WRITTEN IN LATER NOTES (OPTIONAL FOR NOW)

    ## Eigen Values, Vectors & Space

    > For a matrix $A$ in $\mathbb{C}^{n\times n}$, if there is a number $c \in \mathbb{C}$ and a vector $V \ne 0$ & $V \in \mathbb{C}^n$ such that:
    >
    > $AV = c.V$       or          $E = \{V \in \mathbb{C}^n:  AV = c.V\}$
    >
    > then $c$ is called an ***eigenvalue*** of $A$ and $V$ is called an ***eigenvector*** of $A$ associated with $c$.

    Consider, the above defined set:

    $E = \{V \in \mathbb{C}^n: AV = c.V\}$

    - <u>*Closure Under Scalar Multiplication*</u>

        Clearly, if $V \in E$:

        $A.V = c.V$

        then $t.V \in E$ (here, $t$ is any arbitrary complex number):

        $A(tV) = t(AV) = t(c.V) = c(t.V)$   $←$ (1)

    - <u>*Closure Under Addition*</u>

        furthermore, if $x_1$ & $x_2$ are in $E$, then

        $A.V_1 = c.V_1$  &   $A.V_2 = c.V_2$

        thus,

        $A(V_1 + V_2) = A.V_1 + A.V_2 = c.V_1 + c.V_2 = c.(V_1 + V_2)$    $←$ (2)

        From the above two results, it is safe to say that $E$ is closed under scalar multiplication and vector addition, hence making it a subspace of $\mathbb{C}^n$. Further, it is clear that $0 \in E$, and rest of the non zero elements being eigenvectors of $A$ corresponding to the eigenvalue $c$.

    > Hence, now we can formally define **eigenspace** for $A$ corresponding to the *eigenvalue* $c$ as the collection of *eigenvectors* corresponding to $c$ adjoined with the 0 vector.
    >
    > $E_c(A) = \{V: A.V = c.V\}$

    ## Hermitian & Unitary Matrices

    ![Hermitian & Unitary Matrices - figure 42](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-42.png)

    > A $n \times n$ matrix $A$ is called **hermitian** if $A^\dagger = A$ (i.e. $A^T = \overline{A}$). Such matrices are also referred to as **self adjoint operators**.

    - For a $n \times n$ hermitian matrix $A$, we have:
        1. $\forall V, V^{'} \in \mathbb{C}^n : \braket{AV | V^{'}} = \braket{V | AV^{'}}$

            ![Hermitian & Unitary Matrices - figure 43](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-43.png)

            Following this property, we also now formally define a **self adjoint operator** (linear transformation).

            ![Hermitian & Unitary Matrices - figure 44](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-44.png)

        2. All ***eigenvalues*** are real:

            ![Hermitian & Unitary Matrices - figure 45](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-45.png)

        3. ***Distinct eigenvectors*** with ***distinct eigenvalues*** are ***orthogonal***

            ![Hermitian & Unitary Matrices - figure 46](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-46.png)

        4. **Spectral Theorem for Finite-Dimensional Self-Adjoint Operators**

            Every self-adjoint operator $A$ (on a finite complex vector space $\mathbb{V}$) can be represented by a diagonal matrix whose diagonal entries are the eigenvalues of A, and whose eigenvectors form an orthonormal basis for the finite complex vector space $\mathbb{V}$ (termed as **eigenbasis**).

    > A $n \times n$ matrix $A$ is called **unitary** if $A\star A^{\dagger} = A^{\dagger} \star A = I_n$ .
    >
    > *(Note: not all invertible matrices are **unitary**).*

    - For a $n \times n$ unitary matrix $A$, we have:
        1. **Preservation of inner product** & **Norm (hence distance too)**:

            For any $V, V^{’} \in \mathbb{C}^n$, we have $\braket{UV | UV^{’}} = \braket{V | V^{'}}$.

            ![Hermitian & Unitary Matrices - figure 47](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-47.png)

            Because, unitary matrices preserve inner products, they also preserve norms: $|UV| = \sqrt{\braket{UV | UV}} = \sqrt{\braket{V | V}} = |V|$

            - **Unit Sphere**

                → A special case arises, when $|V| = 1$ (as, for any unitary matrix $U$, the norm $|UV|$ still remains 1. Hence, giving us a **unit sphere** around the origin.

                ![Hermitian & Unitary Matrices - figure 48](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-48.png)

        2. **Actions performed by unitary matrix are undoable via it’s Adjoint**

            Example:

            Let, $U$ be unitary and further, let $UV = V^{’}$

            then, multiplying with adjoin on both sides, we get:

            $U^{\dagger}UV = U^{\dagger}V^{'}$

            ⇒ $V = U^{\dagger}V^{’}$

            *Hence, exemplating how the effect of the unitary operation on $V$ is undoable.*

    ## Cartesian & Tensor Product of Vectors

    - **Cartesian Product** of two vector spaces (say, $\mathbb{V}_1 \in \mathbb{C}^m$ & $\mathbb{V}_2 \in \mathbb{C}^n$), simply results in all possible pair of vectors $(V, V^{’})$, where $V \in \mathbb{V}_1$ & $V \in \mathbb{V}_2$. The resulting vector space $\in \mathbb{C}^{m+n}$. Mathematically:

        $\times : \mathbb{C}^{m} \times \mathbb{C}^{n} = \mathbb{C}^{m+n}$

        > **Cartesian Product** of two vector spaces may be thought of as the vector space whose states are the states of *one of the two* systems it’s derived from, *or both*.

    - **Tensor Product** of two matrices:

        > Mathematically, the tensor product of matrices, is a function:
        >
        > $\otimes : \mathbb{C}^{m \times m^{'}} \times \mathbb{C}^{n \times n^{'}} \longrightarrow \mathbb{C}^{mn \times m^{'}n^{'}}$
        >
        > and it is defined as:
        >
        > $(A \otimes B)[j, k] = A[j/n,k/m]  \times B[j \% n, k \% m]$
        >
        > it is derived, that for vectors:
        >
        > $\otimes : \mathbb{C}^{m} \times \mathbb{C}^{n} \longrightarrow \mathbb{C}^{m\times n}$

        Consider two matrices:

        ![Cartesian & Tensor Product of Vectors - figure 49](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-49.png)

        The tensor product of these two matrices, is then defined as:

        ![Cartesian & Tensor Product of Vectors - figure 50](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-50.png)

    ## Tensor Product of Vector Spaces

    > If $\mathbb{V}$ defines one quantum system & $\mathbb{V}^{’}$ describes another, then their tensor product describes both quantum systems as one.
    >
    > ---
    >
    > Mathematically, the **tensor product** of two vector spaces $\mathbb{V}$ & $\mathbb{V}^{'}$, is defined as:
    >
    > $\{V \otimes V^{’} | V \in \mathbb{V}$ & $V^{’} \in \mathbb{V}^{’}\}$   i.e. set of tensors of all vectors.

    - A typical element of $\mathbb{V} \otimes \mathbb{V}^{’}$ lookes like this:

        $c_0(V_0 \otimes V_0^{’}) + c_1(V_1 \otimes V_1^{’}) + \dots + c_{p-1}(V_{p-1} \otimes V_{p-1}^{’})$

        ![Tensor Product of Vector Spaces - figure 51](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-51.png)

    - Rewriting rules for the tensor product vector space:

        ![Tensor Product of Vector Spaces - figure 52](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-52.png)

    - $(A \star A’) \otimes (B \star B’) = (A \otimes B) \star (A’ \otimes B’)$
    - $A \otimes (B \otimes C) = (A \otimes B) \otimes C$
    - $(A \otimes B)^{\dagger} = A^{\dagger} \otimes B ^{\dagger}$
    - **Basis of the Tensor Product Vector Space**

        Let,

        1. Vector space $\mathbb{V} \in \mathbb{C}^n$ have a basis $B = \{B_0, B_1, \dots,B_{m-1}\}$. Then, every vector $V \in \mathbb{V}$ can be written as $V = \sum_{i = 0}^{m-1} c_i.B_i$.
        2. Vector space $\mathbb{V'} \in \mathbb{C}^m$ have a basis  $B' = \{B'_0, B'_1, \dots,B'_{n-1}\}$. Then, every vector $V' \in \mathbb{V'}$ can be written as $V' = \sum_{i = 0}^{n-1} c'_i.B'_i$.

        Then,  the basis for $\mathbb{V} \otimes \mathbb{V’}$ will be the set of vectors:

        $\{B_j \otimes B'_k | j = 0,1,\dots,m-1$ & $k = 0,1,\dots,n-1\}$

        Hence, every element

        $\sum_{i = 0}^{p-1} c_i(V_i \otimes V’_i) \in \mathbb{V} \otimes \mathbb{V'}$

        can be written as (in terms of basis):

        $c_{0,0}(B_0 \otimes B’_0) + c_{1,0}(B_1 \otimes B’_0) \dots + c_{m-1,n-1}(B_{m-1} \otimes B’_{n-1})$

        ![Tensor Product of Vector Spaces - figure 53](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-53.png)

    - **Seperable & Entagled Tensors**:

        We call a vector that can be written as the tensor of two vectors **separable**. Example:

        ![Tensor Product of Vector Spaces - figure 54](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-54.png)

        In contrast, a vector that cannot be written as the tensor of two vectors (but can be written as the nontrivial sum of such tensors) shall be called **entangled**. Example:

        ![Tensor Product of Vector Spaces - figure 55](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-55.png)

```definition
term: Transpose
aliases:
  - transposed
meaning: The matrix obtained by exchanging rows and columns, without complex conjugation.
global: true
```

```definition
term: Quantum system
aliases:
  - quantum systems
meaning: A physical system described using a quantum state and observables.
global: true
```

```definition
term: Zero vector
meaning: The additive identity of a vector space. It cannot represent a normalized quantum state.
global: true
```

```definition
term: Additive inverse
meaning: The vector that sums with a given vector to produce the zero vector.
```

```definition
term: Isomorphic
aliases:
  - isomorphism
meaning: Related by an invertible mapping that preserves the relevant mathematical structure.
```

```definition
term: Norm
meaning: The length assigned to a vector. In a Hilbert space it is the square root of its inner product with itself.
global: true
```

```definition
term: Square matrix
aliases:
  - square matrices
meaning: A matrix with the same number of rows and columns.
```

```definition
term: Diagonal matrix
aliases:
  - diagonal matrices
meaning: A matrix in which every off-diagonal entry is zero.
global: true
```

```definition
term: Quantum computing
aliases:
  - quantum computation
meaning: Computation that encodes information in quantum states and uses interference, transformations and measurement to process it.
global: true
```

```definition
term: Qubit
full: Quantum bit
aliases:
  - qubits
  - quantum bits
meaning: A two-level quantum system. A pure state is a normalized superposition of two orthogonal basis states.
global: true
```

```definition
term: Superposition
aliases:
  - superposition state
  - superpositions
meaning: A linear combination of quantum states whose complex coefficients are probability amplitudes.
global: true
```

```definition
term: Complex number
aliases:
  - complex numbers
meaning: A number with real and imaginary parts, written as a plus i times b, where i squared is minus one.
global: true
```

```definition
term: Complex conjugate
aliases:
  - conjugate
meaning: The number obtained by reversing the sign of the imaginary part.
global: true
```

```definition
term: Dirac notation
aliases:
  - bra-ket notation
meaning: The bra-ket notation for state vectors, dual vectors and their products.
```

```definition
term: Ket
aliases:
  - kets
meaning: A state-space vector in Dirac notation, represented in a basis by a column of amplitudes.
global: true
```

```definition
term: Bra
aliases:
  - bras
meaning: A dual vector acting on a ket to produce a scalar. The matching bra is the conjugate transpose of the ket.
global: true
```

```definition
term: Vector space
aliases:
  - vector spaces
meaning: A collection of vectors closed under addition and scalar multiplication and satisfying the vector-space axioms.
global: true
```

```definition
term: Hilbert space
aliases:
  - Hilbert spaces
meaning: A complete inner-product space used to represent quantum states.
global: true
```

```definition
term: Subspace
aliases:
  - subspaces
meaning: A subset of a vector space that is itself a vector space under the same operations.
global: true
```

```definition
term: Scalar multiplication
meaning: Multiplying every component of a vector by the same scalar.
global: true
```

```definition
term: Linear combination
aliases:
  - linear combinations
meaning: A sum of vectors multiplied by scalar coefficients.
global: true
```

```definition
term: Span
aliases:
  - spanning set
meaning: The set of all linear combinations of a specified collection of vectors.
global: true
```

```definition
term: Linearly independent
aliases:
  - linear independence
meaning: A collection for which only the all-zero coefficients give a zero linear combination.
global: true
```

```definition
term: Basis
aliases:
  - bases
meaning: A linearly independent set that spans a vector space, giving every vector a unique coordinate representation.
global: true
```

```definition
term: Inner product
aliases:
  - inner products
meaning: A scalar pairing of two vectors that defines lengths and angles and is conjugate symmetric over complex spaces.
global: true
```

```definition
term: Orthogonal
aliases:
  - orthogonality
meaning: Two vectors are orthogonal when their inner product vanishes.
global: true
```

```definition
term: Orthonormal basis
aliases:
  - orthonormal bases
  - orthonormal set
meaning: A spanning set of mutually orthogonal unit vectors.
global: true
```

```definition
term: Normalized
aliases:
  - normalised
meaning: A state vector is normalized when its inner product with itself is one.
global: true
```

```definition
term: Gram-Schmidt
aliases:
  - Gram-Schmidt orthogonalization
meaning: A procedure that subtracts projections onto earlier basis vectors and normalizes the remainder to construct an orthonormal basis.
```

```definition
term: Cauchy-Schwarz inequality
aliases:
  - Cauchy-Schwartz inequality
meaning: The absolute inner product of two vectors cannot exceed the product of their lengths.
```

```definition
term: Triangle inequality
meaning: The length of a sum of vectors is at most the sum of their lengths.
```

```definition
term: Hermitian conjugate
aliases:
  - conjugate transpose
  - Hermitian adjoint
  - adjoint
meaning: The transpose of a matrix after complex conjugating each entry, representing the adjoint in orthonormal bases.
global: true
```

```definition
term: Eigenvector
aliases:
  - eigenvectors
  - eigen vector
  - eigen vectors
meaning: A nonzero vector that an operator maps to a scalar multiple of itself.
global: true
```

```definition
term: Eigenvalue
aliases:
  - eigenvalues
  - eigen value
  - eigen values
meaning: The factor by which an operator scales a corresponding eigenvector.
global: true
```

```definition
term: Eigenspace
aliases:
  - eigen space
meaning: The subspace of solutions of the eigenvalue equation for one eigenvalue, including the zero vector.
```

```definition
term: Operator
aliases:
  - operators
meaning: A map acting on vectors in a state space. Linear operators preserve linear combinations.
global: true
```

```definition
term: Hermitian operator
aliases:
  - Hermitian operators
  - Hermitian matrix
  - Hermitian matrices
  - Hermitian
meaning: An operator equal to its adjoint. Its eigenvalues are real.
global: true
```

```definition
term: Unitary operator
aliases:
  - unitary operators
  - unitary matrix
  - unitary matrices
  - unitary transformation
  - unitary transformations
  - unitary
  - unitaries
meaning: An operator whose adjoint is its inverse. It preserves inner products and total probability.
global: true
```

```definition
term: Spectral decomposition
aliases:
  - spectral theorem
  - spectral decomposition theorem
meaning: Expressing a normal operator as a sum of eigenvalues multiplied by their orthogonal eigenspace projectors.
global: true
```

```definition
term: Trace
meaning: The sum of diagonal matrix entries. It is independent of the basis used to represent an operator.
global: true
```

```definition
term: Cartesian product
meaning: The set of ordered pairs obtained by choosing one element from each of two sets.
```

```definition
term: Tensor product
aliases:
  - tensor products
meaning: A construction combining vector spaces into a composite space whose dimension is the product of their dimensions.
global: true
```

```definition
term: Measurement
aliases:
  - measurements
  - quantum measurement
  - quantum measurements
meaning: A procedure producing a classical outcome with probabilities determined by the state and measurement operators.
global: true
```

```definition
term: Entanglement
aliases:
  - quantum entanglement
  - entangled
  - entangled state
  - entangled states
meaning: Correlations of a joint quantum state that cannot be represented as a probabilistic mixture of product states.
global: true
```
