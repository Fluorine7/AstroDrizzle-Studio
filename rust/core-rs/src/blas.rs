//! Matrix products with NumPy-compatible accumulation order.
//!
//! NumPy uses the OpenBLAS row-major kernel for two C-contiguous operands. It
//! uses the column-major kernel when the logical left operand is a transposed
//! C-order array. Registration differences near one ULP amplify across six
//! alignment passes, so the multiplication path affects the acceptance result.

use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;
use ndarray::{Array2, ArrayView2};

type Dgemm = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i64,
    i64,
    i64,
    f64,
    *const f64,
    i64,
    *const f64,
    i64,
    f64,
    *mut f64,
    i64,
);

type Dgesv = unsafe extern "C" fn(i32, i64, i64, *mut f64, i64, *mut i64, *mut f64, i64) -> i64;

struct OpenBlas {
    _library: Library,
    dgemm: Dgemm,
    dgesv: Dgesv,
}

// Calls are synchronized by the owning alignment path.
unsafe impl Send for OpenBlas {}
unsafe impl Sync for OpenBlas {}

static OPENBLAS: OnceLock<Option<OpenBlas>> = OnceLock::new();

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_COL_MAJOR: i32 = 102;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

pub(crate) fn matmul_c_order(left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>) -> Array2<f64> {
    let (rows, inner) = left.dim();
    let (right_inner, columns) = right.dim();
    assert_eq!(inner, right_inner, "matrix dimensions differ");
    if rows == 0 || inner == 0 || columns == 0 {
        return Array2::zeros((rows, columns));
    }
    if cfg!(debug_assertions) {
        // Keep the fast regression suite practical. `cargo test --release`
        // exercises the production OpenBLAS path.
        return left.dot(&right);
    }
    let left = left.as_standard_layout().to_owned();
    let right = right.as_standard_layout().to_owned();
    let mut output = Array2::zeros((rows, columns));
    if let Some(blas) = openblas() {
        unsafe {
            (blas.dgemm)(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                rows as i64,
                columns as i64,
                inner as i64,
                1.0,
                left.as_ptr(),
                inner as i64,
                right.as_ptr(),
                columns as i64,
                0.0,
                output.as_mut_ptr(),
                columns as i64,
            );
        }
        output
    } else {
        naive_matmul(left.view(), right.view())
    }
}

/// Multiply `left_backing.transpose()` by `right` using NumPy's F-order path.
pub(crate) fn matmul_transposed_left(
    left_backing: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
) -> Array2<f64> {
    let (inner, columns) = left_backing.dim();
    let (right_inner, right_columns) = right.dim();
    assert_eq!(inner, right_inner, "matrix dimensions differ");
    if columns == 0 || inner == 0 || right_columns == 0 {
        return Array2::zeros((columns, right_columns));
    }
    if cfg!(debug_assertions) {
        return left_backing.t().dot(&right);
    }
    let left = left_backing.as_standard_layout().to_owned();
    let right = right.as_standard_layout().to_owned();
    // The column-major result has (right_columns, columns) in C memory order.
    let mut transposed = Array2::zeros((right_columns, columns));
    if let Some(blas) = openblas() {
        unsafe {
            (blas.dgemm)(
                CBLAS_COL_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                columns as i64,
                right_columns as i64,
                inner as i64,
                1.0,
                left.as_ptr(),
                columns as i64,
                right.as_ptr(),
                right_columns as i64,
                0.0,
                transposed.as_mut_ptr(),
                columns as i64,
            );
        }
        transposed.reversed_axes().as_standard_layout().to_owned()
    } else {
        naive_matmul(left.t(), right.view())
    }
}

pub(crate) fn solve3(mut matrix: [[f64; 3]; 3], mut rhs: [f64; 3]) -> [f64; 3] {
    if !cfg!(debug_assertions)
        && let Some(blas) = openblas()
    {
        let mut pivots = [0_i64; 3];
        let info = unsafe {
            (blas.dgesv)(
                CBLAS_ROW_MAJOR,
                3,
                1,
                matrix.as_mut_ptr().cast(),
                3,
                pivots.as_mut_ptr(),
                rhs.as_mut_ptr(),
                1,
            )
        };
        if info == 0 {
            return rhs;
        }
    }
    gaussian_solve(matrix, rhs)
}

fn naive_matmul(left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>) -> Array2<f64> {
    let (rows, inner) = left.dim();
    let (_, columns) = right.dim();
    Array2::from_shape_fn((rows, columns), |(row, column)| {
        let mut value = 0.0;
        for index in 0..inner {
            value = left[(row, index)].mul_add(right[(index, column)], value);
        }
        value
    })
}

fn openblas() -> Option<&'static OpenBlas> {
    OPENBLAS
        .get_or_init(|| {
            let library = candidate_paths()
                .into_iter()
                .find_map(|path| unsafe { Library::new(&path) }.ok())?;
            let dgemm = unsafe { *library.get::<Dgemm>(b"scipy_cblas_dgemm64_\0").ok()? };
            let dgesv = unsafe { *library.get::<Dgesv>(b"scipy_LAPACKE_dgesv64_\0").ok()? };
            Some(OpenBlas {
                _library: library,
                dgemm,
                dgesv,
            })
        })
        .as_ref()
}

fn gaussian_solve(mut matrix: [[f64; 3]; 3], mut rhs: [f64; 3]) -> [f64; 3] {
    for row in 0..3 {
        let mut pivot = row;
        for candidate in row + 1..3 {
            if matrix[candidate][row].abs() > matrix[pivot][row].abs() {
                pivot = candidate;
            }
        }
        matrix.swap(row, pivot);
        rhs.swap(row, pivot);
        if matrix[row][row].abs() < 1e-15 || !matrix[row][row].is_finite() {
            return [0.0; 3];
        }
        for target in row + 1..3 {
            let factor = matrix[target][row] / matrix[row][row];
            for column in row + 1..3 {
                matrix[target][column] -= factor * matrix[row][column];
            }
            rhs[target] -= factor * rhs[row];
        }
    }
    let z = rhs[2] / matrix[2][2];
    let y = (rhs[1] - matrix[1][2] * z) / matrix[1][1];
    [
        (rhs[0] - matrix[0][1] * y - matrix[0][2] * z) / matrix[0][0],
        y,
        z,
    ]
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for variable in ["ASTRO_OPENBLAS_PATH", "OPENBLAS_DLL"] {
        if let Some(path) = std::env::var_os(variable) {
            candidates.push(PathBuf::from(path));
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        for ancestor in executable.ancestors().take(6) {
            candidates.push(ancestor.join("openblas64.dll"));
            candidates.push(ancestor.join("runtime").join("openblas64.dll"));
        }
    }
    candidates.push(PathBuf::from("openblas64.dll"));
    candidates.push(PathBuf::from("libopenblas.dll"));
    let mut unique = Vec::new();
    for path in candidates {
        if !unique.contains(&path) {
            unique.push(path);
        }
    }
    unique
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;
    use ndarray::array;

    use super::{matmul_c_order, matmul_transposed_left, naive_matmul};

    #[test]
    fn c_order_path_multiplies_two_rectangular_matrices() {
        let left = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let right = array![[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]];
        assert_eq!(
            matmul_c_order(left.view(), right.view()),
            array![[58.0, 64.0], [139.0, 154.0]]
        );
    }

    #[test]
    fn transposed_left_path_multiplies_c_order_backing() {
        let backing = array![[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]];
        let right = array![[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]];
        assert_eq!(
            matmul_transposed_left(backing.view(), right.view()),
            array![[58.0, 64.0], [139.0, 154.0]]
        );
    }

    #[test]
    fn matmul_paths_match_naive_at_registration_dimensions() {
        let left = Array2::from_shape_fn((128, 160), |(y, x)| {
            ((y * 37 + x * 17) % 101) as f64 * 0.03125
        });
        let right = Array2::from_shape_fn((128, 128), |(y, x)| {
            ((y * 13 + x * 29) % 103) as f64 * 0.0625
        });
        let expected = naive_matmul(left.t(), right.view());
        let actual = matmul_transposed_left(left.view(), right.view());
        let error = (&actual - &expected)
            .mapv(f64::abs)
            .into_iter()
            .fold(0.0, f64::max);
        assert!(error < 1e-10, "error={error}");

        let right = Array2::from_shape_fn((128, 160), |(y, x)| {
            ((y * 11 + x * 31) % 107) as f64 * 0.125
        });
        let expected = naive_matmul(actual.view(), right.view());
        let result = matmul_c_order(actual.view(), right.view());
        let error = (&result - expected)
            .mapv(f64::abs)
            .into_iter()
            .fold(0.0, f64::max);
        assert!(error < 1e-10, "error={error}");
    }
}
