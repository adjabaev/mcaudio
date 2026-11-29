//! The few dense kernels the engine needs.
//!
//! On macOS the matrix products go to Accelerate (it uses the AMX units and is
//! several times faster than portable code); elsewhere `matrixmultiply` and
//! rayon do the work.

use rayon::prelude::*;

/// Dot product with 8 independent accumulators, so the compiler can vectorise it.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// Sum of squares, accumulated in f64.
pub fn energy(a: &[f32]) -> f64 {
    a.iter().map(|&v| (v as f64) * (v as f64)).sum()
}

/// `C (m x n) = A (m x k) · B (n x k)^T`, all row-major and contiguous.
pub fn gemm_nt(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    unsafe {
        accelerate::cblas_sgemm(
            accelerate::ROW_MAJOR,
            accelerate::NO_TRANS,
            accelerate::TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
    #[cfg(not(target_os = "macos"))]
    unsafe {
        // B^T element (kk, j) is b[j * k + kk]: row stride 1, column stride k.
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            1,
            k as isize,
            0.0,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

/// `y (m) = A (m x k) · x (k)`.
pub fn gemv(a: &[f32], m: usize, k: usize, x: &[f32], y: &mut [f32]) {
    assert!(a.len() >= m * k && x.len() >= k && y.len() >= m);
    #[cfg(target_os = "macos")]
    unsafe {
        accelerate::cblas_sgemv(
            accelerate::ROW_MAJOR,
            accelerate::NO_TRANS,
            m as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            x.as_ptr(),
            1,
            0.0,
            y.as_mut_ptr(),
            1,
        );
    }
    #[cfg(not(target_os = "macos"))]
    {
        y[..m]
            .par_chunks_mut(256)
            .enumerate()
            .for_each(|(ci, out)| {
                for (j, o) in out.iter_mut().enumerate() {
                    let row = ci * 256 + j;
                    *o = dot(&a[row * k..(row + 1) * k], &x[..k]);
                }
            });
    }
}

/// `y[i] = A[rows[i]] · x` for a handful of rows.
/// `out[q] = a[rows[q]] · x`, reading only the first `len[r]` floats of row `r`
/// (the rest of the row must be zero).
pub fn dots_rows(a: &[f32], k: usize, len: &[u32], rows: &[usize], x: &[f32], out: &mut [f32]) {
    let one = |r: usize| {
        let n = len[r] as usize;
        dot(&a[r * k..r * k + n], &x[..n])
    };
    if rows.len() >= 64 {
        out.par_iter_mut()
            .zip(rows.par_iter())
            .for_each(|(o, &r)| *o = one(r));
    } else {
        for (o, &r) in out.iter_mut().zip(rows) {
            *o = one(r);
        }
    }
}

#[cfg(target_os = "macos")]
mod accelerate {
    use std::os::raw::c_int;
    pub const ROW_MAJOR: c_int = 101;
    pub const NO_TRANS: c_int = 111;
    pub const TRANS: c_int = 112;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        pub fn cblas_sgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
        pub fn cblas_sgemv(
            order: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            x: *const f32,
            incx: c_int,
            beta: f32,
            y: *mut f32,
            incy: c_int,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_matches_naive() {
        let (m, k, n) = (5, 37, 9);
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 % 13) as f32) * 0.1).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i * 5 % 11) as f32) * 0.1).collect();
        let mut c = vec![0.0; m * n];
        gemm_nt(&a, m, k, &b, n, &mut c);
        for i in 0..m {
            for j in 0..n {
                let want = dot(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k]);
                assert!((c[i * n + j] - want).abs() < 1e-3);
            }
        }
        let mut y = vec![0.0; n];
        gemv(&b, n, k, &a[..k], &mut y);
        for j in 0..n {
            assert!((y[j] - dot(&b[j * k..(j + 1) * k], &a[..k])).abs() < 1e-3);
        }
    }
}
