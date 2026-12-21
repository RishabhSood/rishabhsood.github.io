---
title: "Universal Quantum Gates"
date: 2025-12-04 21:40 +0530
description: "Multiple controls, two-level unitaries and the construction of universal gate sets."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: quantum-gates-circuits
order: 1
---

```import-definitions
from: glossary
terms:
  - cnot
  - controlled-gate
  - hermitian-conjugate
  - identity-matrix
  - matrix
  - measurement
  - normalized
  - operator
  - quantum-circuit
  - quantum-state
  - qubit
  - unitary-operator
```

### Multiple-Qubit Conditioning

- Suppose, we have $n+k$ qubits, and $U$ is a $k$ qubit unitary operator. Then we defined the controlled operation $C^n(U)$ by the equation:

    $C^n(U)\ket{x_1x_2\dots x_n}\ket{\psi} = \ket{x_1x_2\dots x_n}U^{x_1x_2\dots x_n}\ket{\psi}$

    *Note that $x_1x_2\dots x_n$ in the power of $U$ denotes the product of all bits, or quite simply to say, when all the control bits are 1, the operator will be applied on the $k$ target bits.*

    ![Multiple-Qubit Conditioning - figure 1](/assets/posts/quantum/universal-quantum-gates-01.png)

- For $k \ge 2$, there is the added complication that we don’t (yet) know how to perform arbitrary operations on $k$ qubits.

### Two-Level Unitary Gates

> A Unitary matrix $U \in \mathbb{C}^{n\times n}$ is termed as a $2$-Level Unitary Matrix if it is obtained from a $n \times n$ identity matrix by changing a $2 \times 2$ submatrix in it. (pick two indices $i, j$ & change $I_{i,j}$, $I_{j,i}$, $I_{i,i}$ & $I_{j,j}$.
>
- Examples of a few 2-Level Unitary Matrices:

    ![Two-Level Unitary Gates - figure 2](/assets/posts/quantum/universal-quantum-gates-02.png)

- <u>**Algorithm for Generating 2-Level Unitary Matrices:**</u>

    Given, $U = \left [\begin{matrix}a & d & g \\ b & e & h \\ c & f & i \end{matrix} \right ]$, where $a \dots i \in \mathbb{C}$

    - Our aim is to obtain $U_1, U_2, U_3$ (***2-level Unitaries***), such that:
        - $U_3U_2U_1U = I$, or $\prod_{i=1}^3U_{4-i}U = I$ or
        - $U = U_1^\dagger U_2^\dagger U_3^\dagger$
    - Steps to follow: Turn Each of the lower left triangle elements to 0 (one by one).
    - <u>**Step 1 (element b)**</u>
        - If $b=0$, take

            $U_1 = \left [\begin{matrix}1 & 0 & 0\\ 0 & 1 & 0\\ 0 & 0 & 1\end{matrix} \right ]$

        - else

            $U_1 = \left [\begin{matrix}\large \frac{a^*}{\sqrt{|a|^2 + |b|^2}} & \large \frac{b^*}{\sqrt{|a|^2 + |b|^2}} & 0 \\ \frac{b}{\sqrt{|a|^2 + |b|^2}} & \frac{-a}{\sqrt{|a|^2 + |b|^2}} & 0 \\ 0 & 0 & 1 \end{matrix} \right ]$

        - Giving us:

            $U_1U = \left [\begin{matrix}a' & 0 & g' \\ 0 & e' & h' \\ c' & f' & i' \end{matrix} \right ]$

    - <u>**Step 2 (element c’)**</u>
        - If $c'=0$, take

            $U_2 = \left [\begin{matrix}a'^{*} & 0 & 0\\ 0 & 1 & 0\\ 0 & 0 & 1\end{matrix} \right ]$

        - else

            $U_2 = \left [\begin{matrix}\large \frac{a'^*}{\sqrt{|a'|^2 + |c'|^2}} & \normalsize0 & \large\frac{c'^*}{\sqrt{|a'|^2 + |c'|^2}} \\ \normalsize 0 & 1 & 0 \\\large \frac{c'}{\sqrt{|a'|^2 + |c'|^2}} & \normalsize 0 & \large\frac{-a'}{\sqrt{|a'|^2 + |c'|^2}} \end{matrix} \right ]$

        - Giving us:

            $U_2U_1U = \left [\begin{matrix}1 & 0 & 0 \\ 0 & e'' & h'' \\ 0 & f'' & i'' \end{matrix} \right ]$

    - <u>**Step 3 (Final 2-Level Unitary Matrix by taking adjoint of rest)**</u>

        ⇒ $U_3^\dagger = U_2U_1U$

        ⇒ $U_3 = (U_2U_1U)^\dagger = \left [\begin{matrix}1 & 0 & 0 \\ 0 & e'' & f'' \\ 0 & h'' & i'' \end{matrix} \right ]$

- The total number $2$-level unitary matrices generated from this method are (essentialy number of lower left triangle entries):

    $\le (n-1) + (n-2) + (n-3) \dots + 2 + 1$

    $= \large \frac{n(n-1)}{2} \normalsize = {n \choose 2}$

    Hence, total such matrices $\le {n \choose 2}$

- Generally, for any $n \times n$ matrix, this algorithm generates:

    $\boxed{\prod_{i=1}^{n \choose 2}U_{{n \choose 2}-i}U = I}$

    - Remember that, the actual goal of determining these matrices was to find the final representation of the Unitary operator in terms of 2-Level Unitary Matrices, i.e.:
        - $U = U_1^\dagger U_2^\dagger U_3^\dagger$
- As, we’ll be working with $m$ qubit systems, the Unitary Matrices we’ll work with would be of the order $2^m \times 2^m$.

### Universal Application of Single Qubit & CNOT Gates

- Single QUBIT & CNOT Gates can be used to implement an arbitrary 2-Level Unitary Operation on a State Space of m-Qubits.
- Assume, the algorithm discussed above generated the 2-Level Unitary matrices $U_i^\dagger$ for a given operator $U$.
- <u>Steps for Implementing a **2-Level Unitary matrix**:</u>
    - For a given 2-Level Unitary Operator($U_i^\dagger$), Identify the non-trivial unitary submatrix ($\tilde{U_i}$), as shown (for a 3-qubit system : hence dimension is $2^3 \times 2^3$):

        $U_i^\dagger = \left [\begin{matrix}a &0 &0 &0 &0 &0 &0 &c\\0 &1 &0 &0 &0 &0 &0 &0\\0 &0 &1 &0 &0 &0 &0 &0\\0 &0 &0 &1 &0 &0 &0 &0\\0 &0 &0 &0 &1 &0 &0 &0\\0 &0 &0 &0 &0 &1 &0 &0\\0 &0 &0 &0 &0 &0 &1 &0\\b &0 &0 &0 &0 &0 &0 &d\end{matrix} \right ]$       $\tilde{U_i} = \left [\begin{matrix}a & c \\ b & d\end{matrix} \right ]$

    - Now, we’ll learn how to implement $U_i^\dagger$ with the help of the above presented non-trivial unitary submatrix $\tilde{U_i}$ & CNOT operators. Before that, let’s take a quick look at what are gray codes.
    - <u>**Gray Codes**</u>

        A list of binary sequence, in which adjacent sequences differ by exactly one bit. Example :

        000

        001

        011

        111

    - For the 3-qubit 2-Level Unitary Operator defined above, we note that:

        $U_i^\dagger\ket{000} = a\ket{000} + c\ket{111}$

        $U_i^\dagger\ket{111} = b\ket{000} + d\ket{111}$

        for the rest of the states:

        $U_i^\dagger\ket{010} = \ket{010}$

        $U_i^\dagger\ket{011} = \ket{011}$

        $\vdots$

        $U_i^\dagger\ket{110} = \ket{110}$

    - *Thus, the non-trivial rows are : $\ket{000}$ & $\ket{111}$, and the corresponding non-trivial submatrix was found to be:*

        $\tilde{U_i} = \left [\begin{matrix}a & c \\ b & d\end{matrix} \right ]$

    - Generate the list of graycodes transition sequence from the the first non-trivial row bit-sequence ($\ket{000}$) to the second non-trivial row bit-sequence ($\ket{111}$) :

        $\begin{matrix}000 & 001 & 011 & 111\end{matrix}$

    - Moving down the generated sequence, take 2 adjancent rows $i$ & $i+1$ at a time and mark:
        - o on bits indicating 0,
        - $\Large \cdot$ on bits indicating 1 in the circuit.
        - If the selected rows are last and $2^{nd}$ last, apply:
            - $\boxed{\tilde{U_i}}$ on the bit where inversion occurs in the selected two adjacent rows.
        - Otherwise, apply:
            - **$\oplus$** on the bit where inversion occurs in the selected two adjacent rows.

            ![Universal Application of Single Qubit & CNOT Gates - figure 3](/assets/posts/quantum/universal-quantum-gates-03.png)

    - Simply mirror the connections made before the appication of $\boxed{\tilde{U_i}}$  to its right:

        ![Universal Application of Single Qubit & CNOT Gates - figure 4](/assets/posts/quantum/universal-quantum-gates-04.png)

    - That’s it! You have succesfully implemented the Quantum Circuit for the 2-Level Unitary Matrix:

        ![Universal Application of Single Qubit & CNOT Gates - figure 5](/assets/posts/quantum/universal-quantum-gates-05.png)

- Implementing a Unitary Operator from its 2-Level Unitary matrix $U_i^\dagger$ subcircuits (each generated using the steps mentioned above):
    - Consider, a $2$-qubit system for this example. Then, its Unitary Operator $U$  will be of order $2^2 \times 2^2$. Which tells us that for the representation:

        $\boxed{\prod_{i=1}^{n \choose 2}U_{{n \choose 2}-i}U = I}$    &   $\boxed{U = \prod_{i=1}^{n \choose 2}U_i^\dagger}$

        there will be a maximum (worst case scenario) of ${n \choose 2}$ 2-Level Unitary matrices $U_i^\dagger$ generated.

    - As, we have taken a 2 Qubit system, the maximum number of 2-Level Unitary matrices generated = ${n \choose 2}$ = 6.
    - Then, the circuit represenation for the Unitary Operator $U$ will be given as follows:

        ![Universal Application of Single Qubit & CNOT Gates - figure 6](/assets/posts/quantum/universal-quantum-gates-06.png)

<u>**ERRORS**</u>

Suppose $U$ & $V$ are Unitary Operators on a $m$-qubit system, such that:

$U \rarr$ Unitary Matrix we wished to implement

$V \rarr$ Unitary Matrix we Actually Implemented.

- Then, the approximation error is:

    $E(U, V) = max_{\ket{\psi}}||(U-V)\ket{\psi}||$

    - Here, $\ket{\psi}$ is a normalized Quantum State, &
    - $E(U,V)$ is being determined as maximum over all instances of $\ket{\psi}$.
- A small value of $E(U, V)$ indicates that any measurement on $V\ket{\psi}$ will give approximately the same result as $U\ket{\psi}$.

```definition
term: Two-level unitary
aliases:
  - two-level unitaries
  - 2-level unitaries
  - 2-level unitary matrix
meaning: A unitary acting nontrivially on only two basis directions and leaving the rest fixed.
```

```definition
term: Gray code
aliases:
  - Gray codes
meaning: An ordering of bit strings in which consecutive strings differ at exactly one position.
```
