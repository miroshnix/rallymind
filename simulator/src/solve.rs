//! A small damped Newton solver for N equations in N unknowns (N <= 3), with a forward
//! difference Jacobian, step halving and box bounds.

pub fn norm<const N: usize>(r: &[f64; N]) -> f64 {
    r.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Solves J x = b by Gaussian elimination with partial pivoting.
pub fn linear<const N: usize>(mut j: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for c in 0..N {
        let p = (c..N).max_by(|&a, &b2| j[a][c].abs().total_cmp(&j[b2][c].abs()))?;
        if j[p][c].abs() < 1e-14 {
            return None;
        }
        j.swap(c, p);
        b.swap(c, p);
        for r in c + 1..N {
            let f = j[r][c] / j[c][c];
            let pivot_row = j[c];
            for (k, x) in j[r].iter_mut().enumerate().skip(c) {
                *x -= f * pivot_row[k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; N];
    for c in (0..N).rev() {
        let mut s = b[c];
        for k in c + 1..N {
            s -= j[c][k] * x[k];
        }
        x[c] = s / j[c][c];
    }
    Some(x)
}

/// Finds x with |f(x)| < tol, starting from x0. f returns None where it is undefined (the
/// solver then steps back). `h` are the difference steps, `lo`/`hi` the bounds.
pub fn newton<const N: usize>(
    f: &dyn Fn(&[f64; N]) -> Option<[f64; N]>,
    x0: [f64; N],
    h: [f64; N],
    lo: [f64; N],
    hi: [f64; N],
    tol: f64,
    max_iter: usize,
) -> Option<([f64; N], [f64; N])> {
    let mut x = x0;
    let mut r = f(&x)?;
    for _ in 0..max_iter {
        if norm(&r) < tol {
            return Some((x, r));
        }
        let mut j = [[0.0; N]; N];
        for k in 0..N {
            let mut xk = x;
            let mut hk = h[k];
            if xk[k] + hk > hi[k] {
                hk = -hk;
            }
            xk[k] += hk;
            let rk = match f(&xk) {
                Some(rk) => rk,
                None => {
                    xk[k] = x[k] - hk;
                    hk = -hk;
                    f(&xk)?
                }
            };
            for i in 0..N {
                j[i][k] = (rk[i] - r[i]) / hk;
            }
        }
        let dx = linear(j, r)?;
        let mut lam = 1.0;
        let mut moved = false;
        for _ in 0..8 {
            let mut xn = x;
            for k in 0..N {
                xn[k] = (x[k] - lam * dx[k]).clamp(lo[k], hi[k]);
            }
            if let Some(rn) = f(&xn)
                && norm(&rn) < norm(&r)
            {
                x = xn;
                r = rn;
                moved = true;
                break;
            }
            lam *= 0.5;
        }
        if !moved {
            break;
        }
    }
    if norm(&r) < tol { Some((x, r)) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_nonlinear_system() {
        let f = |x: &[f64; 2]| Some([x[0] * x[0] + x[1] - 3.0, x[0] - x[1] + 1.0]);
        let (x, _) = newton(
            &f,
            [0.5, 0.5],
            [1e-6, 1e-6],
            [-5.0, -5.0],
            [5.0, 5.0],
            1e-10,
            30,
        )
        .unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-6 && (x[1] - 2.0).abs() < 1e-6,
            "{x:?}"
        );
    }
}
