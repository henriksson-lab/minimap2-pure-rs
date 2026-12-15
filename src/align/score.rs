/// Invalid dimensions, scores, or allocation request for a KSW scoring matrix.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MatrixError {
    #[error("scoring matrix dimension must be in 1..=127")]
    Dimension,
    #[error("score magnitude must fit the signed byte scoring matrix")]
    Score,
    #[error("failed to reserve scoring matrix storage")]
    Allocation(#[from] std::collections::TryReserveError),
}

fn resize_matrix(m: i32, mat: &mut Vec<i8>) -> Result<usize, MatrixError> {
    if !(1..=i32::from(i8::MAX)).contains(&m) {
        return Err(MatrixError::Dimension);
    }
    let m = m as usize;
    mat.try_reserve_exact((m * m).saturating_sub(mat.len()))?;
    mat.resize(m * m, 0);
    Ok(m)
}

/// Generate a simple matrix, returning an error for invalid dimensions or scores.
/// The output is unchanged on error.
pub fn try_gen_simple_mat(
    m: i32,
    mat: &mut Vec<i8>,
    a: i32,
    b: i32,
    sc_ambi: i32,
) -> Result<(), MatrixError> {
    check_scores(a, &[b, sc_ambi])?;
    let m = resize_matrix(m, mat)?;
    fill_matrix(m, mat, a, b, b, sc_ambi);
    Ok(())
}

/// Generate a transition-aware matrix, returning an error for invalid inputs.
/// The output is unchanged on error.
pub fn try_gen_ts_mat(
    m: i32,
    mat: &mut Vec<i8>,
    a: i32,
    b: i32,
    transition: i32,
    sc_ambi: i32,
) -> Result<(), MatrixError> {
    check_scores(a, &[b, transition, sc_ambi])?;
    let m = resize_matrix(m, mat)?;
    fill_matrix(
        m,
        mat,
        a,
        b,
        if transition == 0 { b } else { transition },
        sc_ambi,
    );
    Ok(())
}

fn check_scores(a: i32, penalties: &[i32]) -> Result<(), MatrixError> {
    if a.unsigned_abs() > 127 || penalties.iter().any(|p| p.unsigned_abs() > 128) {
        return Err(MatrixError::Score);
    }
    Ok(())
}

/// Generate a simple scoring matrix for DNA (m=5: A,C,G,T,N).
///
/// mat[i*m+j] = match_score if i==j (and i<m-1), else mismatch_penalty (negated).
/// The last row/column (N) gets sc_ambi.
///
/// This is used by minimap2 for standard alignment.
/// Invalid dimensions and failed reservations leave `mat` unchanged. Use
/// [`try_gen_simple_mat`] when the caller needs an error.
///
/// # Parameters
/// * `m` - matrix dimension (5 for DNA: A=0,C=1,G=2,T=3,N=4)
/// * `mat` - output: row-major `m*m` scoring matrix indexed by 4-bit ACGTN codes
/// * `a` - match score (positive)
/// * `b` - mismatch penalty magnitude (stored negated)
/// * `sc_ambi` - ambiguous-base (N) penalty magnitude (stored negated)
pub fn gen_simple_mat(m: i32, mat: &mut Vec<i8>, a: i32, b: i32, sc_ambi: i32) {
    if let Ok(m) = resize_matrix(m, mat) {
        fill_matrix(m, mat, a, b, b, sc_ambi);
    }
}

/// Generate a scoring matrix with transition/transversion distinction.
///
/// Transitions (A<->G, C<->T) get a different penalty than transversions.
/// Invalid dimensions and failed reservations leave `mat` unchanged. Use
/// [`try_gen_ts_mat`] when the caller needs an error.
///
/// # Parameters
/// * `m` - matrix dimension (5 for DNA: A=0,C=1,G=2,T=3,N=4)
/// * `mat` - output: row-major `m*m` scoring matrix indexed by 4-bit ACGTN codes
/// * `a` - match score (positive)
/// * `b` - transversion mismatch penalty magnitude (stored negated)
/// * `transition` - transition mismatch penalty magnitude (stored negated)
/// * `sc_ambi` - ambiguous-base (N) penalty magnitude (stored negated)
pub fn gen_ts_mat(m: i32, mat: &mut Vec<i8>, a: i32, b: i32, transition: i32, sc_ambi: i32) {
    if let Ok(m) = resize_matrix(m, mat) {
        fill_matrix(
            m,
            mat,
            a,
            b,
            if transition == 0 { b } else { transition },
            sc_ambi,
        );
    }
}

fn fill_matrix(m: usize, mat: &mut [i8], a: i32, b: i32, transition: i32, sc_ambi: i32) {
    let a = a.unsigned_abs() as i8;
    let b = b.unsigned_abs().wrapping_neg() as i8;
    let transition = transition.unsigned_abs().wrapping_neg() as i8;
    let sc_ambi = sc_ambi.unsigned_abs().wrapping_neg() as i8;
    for i in 0..m {
        for j in 0..m {
            if i == m - 1 || j == m - 1 {
                mat[i * m + j] = sc_ambi;
            } else if i == j {
                mat[i * m + j] = a;
            } else if (i ^ j) == 2 {
                // A(0)↔G(2) or C(1)↔T(3): transition
                mat[i * m + j] = transition;
            } else {
                mat[i * m + j] = b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gen_simple_mat() {
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, 2, 4, 1);
        assert_eq!(mat.len(), 25);
        // Diagonal (match)
        assert_eq!(mat[0], 2); // A-A
        assert_eq!(mat[6], 2); // C-C
        assert_eq!(mat[12], 2); // G-G
        assert_eq!(mat[18], 2); // T-T
                                // Off-diagonal (mismatch)
        assert_eq!(mat[1], -4); // A-C
                                // N column/row
        assert_eq!(mat[4], -1); // A-N
        assert_eq!(mat[20], -1); // N-A
        assert_eq!(mat[24], -1); // N-N
    }

    #[test]
    fn test_gen_simple_mat_accepts_signed_scores() {
        let mut mat = Vec::new();
        gen_simple_mat(5, &mut mat, -2, -4, -1);
        assert_eq!(mat[0], 2);
        assert_eq!(mat[1], -4);
        assert_eq!(mat[4], -1);
        assert_eq!(mat[24], -1);
    }

    #[test]
    fn test_gen_ts_mat() {
        let mut mat = Vec::new();
        gen_ts_mat(5, &mut mat, 2, 4, 1, 1);
        // A-G (transition): upstream treats transition as the absolute penalty.
        assert_eq!(mat[2], -1);
        // A-C (transversion): -4
        assert_eq!(mat[1], -4);
        // A-A (match): 2
        assert_eq!(mat[0], 2);
    }

    #[test]
    fn test_gen_ts_mat_accepts_signed_transition() {
        let mut mat = Vec::new();
        gen_ts_mat(5, &mut mat, -2, -4, -1, -1);
        assert_eq!(mat[0], 2);
        assert_eq!(mat[1], -4);
        assert_eq!(mat[2], -1);
        assert_eq!(mat[8], -1);
        assert_eq!(mat[10], -1);
        assert_eq!(mat[16], -1);
        assert_eq!(mat[4], -1);
    }

    #[test]
    fn test_gen_ts_mat_zero_transition_falls_back_to_simple_matrix() {
        let mut mat = Vec::new();
        gen_ts_mat(5, &mut mat, 2, 4, 0, 1);

        assert_eq!(mat[2], -4);
        assert_eq!(mat[8], -4);
        assert_eq!(mat[10], -4);
        assert_eq!(mat[16], -4);
    }
}
