use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use umap_core::recursive_arithmetic::{matrix_product_f32, matrix_product_f64};

use super::encode_words;

type MatrixKernel<T> = fn(&[T], &[T], usize, bool, &mut [T]);

fn invalid_shape() -> PyErr {
    PyValueError::new_err("invalid recursive matrix product dimensions")
}

fn shape<T>(buffer: &PyBuffer<T>) -> PyResult<(usize, usize)> {
    match buffer.shape() {
        &[rows, columns] if rows != 0 && columns != 0 => Ok((rows, columns)),
        _ => Err(invalid_shape()),
    }
}

fn product<T: Copy + Default>(
    left: &[T],
    right: &[T],
    inner: usize,
    transpose_left: bool,
    kernel: MatrixKernel<T>,
) -> PyResult<Vec<T>> {
    let size = (left.len() / inner)
        .checked_mul(right.len() / inner)
        .filter(|&n| n <= isize::MAX as usize / size_of::<T>())
        .ok_or_else(invalid_shape)?;
    let mut output = vec![T::default(); size];
    kernel(left, right, inner, transpose_left, &mut output);
    Ok(output)
}

fn multiply<T: Element + Default + Send + Sync>(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    kernel: MatrixKernel<T>,
) -> PyResult<Vec<T>> {
    let left = PyBuffer::<T>::get(left)?;
    let right = PyBuffer::<T>::get(right)?;
    let (_, inner) = shape(&left)?;
    if inner != shape(&right)?.0 {
        return Err(invalid_shape());
    }
    let column_major = !left.is_c_contiguous() && left.is_fortran_contiguous();
    let left = if column_major {
        left.to_fortran_vec(py)?
    } else {
        left.to_vec(py)?
    };
    let right = right.to_vec(py)?;
    py.detach(|| product(&left, &right, inner, column_major, kernel))
}

#[pyfunction]
pub fn _recursive_matrix_product<'py>(
    py: Python<'py>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    float32: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if float32 {
        encode_words(
            py,
            &multiply(py, left, right, matrix_product_f32)?,
            f32::to_ne_bytes,
        )
    } else {
        encode_words(
            py,
            &multiply(py, left, right, matrix_product_f64)?,
            f64::to_ne_bytes,
        )
    }
}

enum MatrixData {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

/// Own one copy of the centered matrix through the randomized PCA products.
#[pyclass(name = "_RecursivePcaMatrix", frozen)]
pub struct RecursivePcaMatrix {
    rows: usize,
    columns: usize,
    data: MatrixData,
}

#[pymethods]
impl RecursivePcaMatrix {
    #[new]
    fn new(py: Python<'_>, matrix: &Bound<'_, PyAny>, float32: bool) -> PyResult<Self> {
        let ((rows, columns), data) = if float32 {
            let matrix = PyBuffer::<f32>::get(matrix)?;
            (shape(&matrix)?, MatrixData::F32(matrix.to_vec(py)?))
        } else {
            let matrix = PyBuffer::<f64>::get(matrix)?;
            (shape(&matrix)?, MatrixData::F64(matrix.to_vec(py)?))
        };
        Ok(Self {
            rows,
            columns,
            data,
        })
    }

    /// Return A @ (A.T @ (A @ sketch)) with a rounding boundary at each product.
    fn sample_range<'py>(
        &self,
        py: Python<'py>,
        sketch: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        match &self.data {
            MatrixData::F32(data) => {
                let sketch = copy_matrix(py, sketch, |(rows, _)| rows == self.columns)?;
                let output = py.detach(|| self.sample(data, &sketch, matrix_product_f32))?;
                encode_words(py, &output, f32::to_ne_bytes)
            }
            MatrixData::F64(data) => {
                let sketch = copy_matrix(py, sketch, |(rows, _)| rows == self.columns)?;
                let output = py.detach(|| self.sample(data, &sketch, matrix_product_f64))?;
                encode_words(py, &output, f64::to_ne_bytes)
            }
        }
    }

    /// Return the reduced matrix Q.T @ A using the same centered input.
    fn project<'py>(
        &self,
        py: Python<'py>,
        basis_transpose: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        match &self.data {
            MatrixData::F32(data) => {
                let basis = copy_matrix(py, basis_transpose, |(_, columns)| columns == self.rows)?;
                let output =
                    py.detach(|| product(&basis, data, self.rows, false, matrix_product_f32))?;
                encode_words(py, &output, f32::to_ne_bytes)
            }
            MatrixData::F64(data) => {
                let basis = copy_matrix(py, basis_transpose, |(_, columns)| columns == self.rows)?;
                let output =
                    py.detach(|| product(&basis, data, self.rows, false, matrix_product_f64))?;
                encode_words(py, &output, f64::to_ne_bytes)
            }
        }
    }
}

impl RecursivePcaMatrix {
    fn sample<T: Copy + Default>(
        &self,
        data: &[T],
        sketch: &[T],
        kernel: MatrixKernel<T>,
    ) -> PyResult<Vec<T>> {
        let sample = product(data, sketch, self.columns, false, kernel)?;
        let projected = product(data, &sample, self.rows, true, kernel)?;
        product(data, &projected, self.columns, false, kernel)
    }
}

fn copy_matrix<T: Element>(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    valid: impl FnOnce((usize, usize)) -> bool,
) -> PyResult<Vec<T>> {
    let matrix = PyBuffer::<T>::get(matrix)?;
    if !valid(shape(&matrix)?) {
        return Err(invalid_shape());
    }
    matrix.to_vec(py)
}
