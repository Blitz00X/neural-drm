## Audit result

I find **no counterexample to the one-step inequality (1)**. The core argument is valid for every integer \(j\ge2\), including \(j=2\) and changes in the active set. There is one secondary misstatement about the prediction masses, and the final sharpness claim requires arguments not contained in the excerpt.

### 1. Accounting recurrence

The recurrence is the exact capped dynamic program. If \(V_t(h)\) is the minimum cost through report \(t\) ending in category \(h\), then
\[
V_t(h)=2\mathbf 1_{\{h\ne i\}}+
\min\{V_{t-1}(h),\min_\ell V_{t-1}(\ell)+j\}.
\]
After subtracting the preceding minimum, the switch option is precisely capped at \(j\). Thus clipping normalized costs at \(j\) loses no information. Directly from \(z=x-2\mathbf e_i\),
\[
c=2+\min z=\min(x_i,2),
\]
and \(z-\min z\) is the new normalized cost vector before clipping. Consequently, \(\sum c\) is exactly the minimum integer path cost, not merely an upper bound.

### 2. Forecast and potential

The water-filling maximizer \(w\) is unique, \(p\) sums to one, and integrality gives \(kw_h\in\mathbb Z\). Hence \(w_h>0\) implies \(w_h\ge1/k\), so \(p_h\ge0\).

However, **if “the smallest positive mass” refers to \(p_h\), that sentence is false**. For example, with \(j=3\), \(m=2\), and \(x=(0,1)\),
\[
w=(5/2,3/2),\qquad k=2,\qquad p=(2/3,1/3),
\]
so the smallest positive \(p_h\) is \(1/3<1/k=1/2\). The correct bound is \(p_h\ge1/(jk)\) when \(p_h>0\). This misstatement is not needed for the subsequent one-step proof.

The potential identities are correct: \(\nabla F(x)=-w\), translation by \(v\) changes \(F\) by \(-bv\), and \(F\ge0\) when \(\min x=0\). Also:

- If \(g=j\), then \(x=(0,j,\ldots,j)\), \(F=(1-1/m)/2=C(x)\), and \(U=0\).
- If \(k=2\) and \(g<j\), the two \(w\)-masses are \((b+g)/2\) and \((b-g)/2\), and \(F=(b-g)^2/4\). When \(j-g\) is even, the smaller mass is at least \(3/2\).

Thus \(U\ge0\).

### 3. One-step inequality and active-set changes

The clipping argument gives \(L\ge0\): either clipping leaves \(F\) unchanged, in which case \(L=C(x')\ge0\), or \(U(x')=0\) and \(L=F(z^0)\ge0\). The translation algebra reducing (1) to (2) is correct.

Along \(x-r\mathbf e_i\), \(dF/dr=w_i(r)\). If \(i\in K\), other positive coordinates can only leave, so \(k(r)\le k\) and
\[
w_i'(r)=1-\frac1{k(r)}\le1-\frac1k.
\]
Integration therefore gives exactly the claimed bound
\[
F(z)-F(x)\le2w_i+2(1-1/k)=2+2jp_i.
\]
If \(i\notin K\), the level is nonincreasing and \(w_i(r)\le r\), hence the increase is at most \(\int_0^2r\,dr=2\). Active-set kinks cause no problem.

For the \(C(x)=1/4\) case:

- If \(i\in K\), both masses remain positive: the other mass decreases by at most \(1\), starting from at least \(3/2\). The post-report gap is \(g+2\), \(g\), or \(g-2\) in the respective \(c=0,1,2\) cases, preserving parity; the clipping endpoint gives \(L\ge1/4\).
- If \(i\notin K\), half-integrality gives \(x_i-\lambda\ge1/2\), so
  \[
  F(z)-F(x)\le\int_0^2(r-\tfrac12)_+\,dr=\frac98,
  \]
  and \(9/8+1/4=11/8<2\).

Finally, when \(g=j\), a nonleader report has \(c=2\), \(p_i=0\), and \(U(x')=1/j\), giving equality:
\[
1+\frac1j=2a.
\]
At \(j=2\), the new masses are \(3/2,3/2\), \(U(x')=1/2\), and both sides equal \(3/2\). The matching-report endpoint gives zero on both sides.

### 4. What does not follow without more assumptions

Summation yields the stated finite-horizon bound, including the additive \(U(0)\) term. To interpret the left side as expected mistakes, \(p_t\) must be used as a **randomized forecast with current internal randomness independent of the current report**. The sustainable, alphabet-independent conclusion follows only after dividing by \(T\) and letting \(T\to\infty\); the additive term prevents an exact finite-horizon sharpness claim.

Finally, the upper bound alone does **not** prove sharpness for every \(m\). That requires the omitted lower-bound construction, its embedding into larger alphabets, and verification that \(B(e,q)\le1/2\) is precisely its validity regime. The separate \(j=1\) assertion also needs its own proof.
