use std::time::Instant;
use crate::config::SolverConfig;
use crate::cuda::buffer::CudaBuffer;
use crate::cuda::ffi::*;
use crate::fem::element::tet10_element_stiffness;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BaseKind {
    BlockJacobi,
    Chebyshev,
    Schwarz,
}

struct ChebyshevData {
    d_diag: CudaBuffer<f64>,
    d_residual: CudaBuffer<f64>,
    d_z: CudaBuffer<f64>,
    d_direction: CudaBuffer<f64>,
    d_adirection: CudaBuffer<f64>,
    degree: usize,
    lambda_min: f64,
    lambda_max: f64,
}

struct SchwarzData {
    d_chol: CudaBuffer<f64>,
    d_patch_start: CudaBuffer<i32>,
    d_patch_count: CudaBuffer<i32>,
    d_weight: CudaBuffer<f64>,
    d_workspace: CudaBuffer<f64>,
    num_patches: usize,
    max_patch_dofs: usize,
}

struct DeflationData {
    d_basis: CudaBuffer<f64>,
    d_coarse_inv: CudaBuffer<f64>,
    d_coeff: CudaBuffer<f64>,
    d_alpha: CudaBuffer<f64>,
    dim: usize,
    basis_name: String,
}

/// GPU preconditioner shared by PCG and FGMRES.
///
/// `chebyshev` is a fixed-degree Matrix-Free Chebyshev semi-iteration starting
/// from zero and using the SPD 3x3 Block-Jacobi inverse B as the inner scaling.
/// With fixed spectral bounds it is a fixed polynomial q(B*A)B.  The identity
/// (B*A)^k B = B(A*B)^k makes the resulting operator symmetric; when the
/// upper spectral bound safely contains the spectrum, the polynomial is
/// positive on the positive spectrum and is suitable for PCG.
///
/// `deflation` is implemented as an SPD additive coarse correction
///     M^-1 = M_base^-1 + Z (Z^T A Z)^-1 Z^T.
/// Keeping the coarse term additive makes it compatible with PCG when the base
/// preconditioner is SPD; FGMRES has no such requirement.
pub struct GpuPreconditioner {
    base_kind: BaseKind,
    d_diag: Option<CudaBuffer<f64>>,
    chebyshev: Option<ChebyshevData>,
    schwarz: Option<SchwarzData>,
    deflation: Option<DeflationData>,
    description: String,
}

impl GpuPreconditioner {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        cfg: &SolverConfig,
        nodes: &[f64],
        elements: &[i32],
        bc_mask: &[i32],
        d_nodes: &CudaBuffer<f64>,
        d_elements: &CudaBuffer<i32>,
        d_bc_mask: &CudaBuffer<i32>,
        num_nodes: usize,
        num_elements: usize,
        youngs_modulus: f64,
        poissons_ratio: f64,
    ) -> Self {
        let requested = cfg.preconditioner.trim().to_ascii_lowercase();
        let (base_kind, use_deflation) = match requested.as_str() {
            "block_jacobi" | "block-jacobi" | "bj" => (BaseKind::BlockJacobi, false),
            "chebyshev" | "cheb" | "matrix_free_chebyshev" | "matrix-free-chebyshev" => {
                (BaseKind::Chebyshev, false)
            }
            "schwarz" | "additive_schwarz" | "additive-schwarz" | "as" => {
                (BaseKind::Schwarz, false)
            }
            "deflation" | "two_level" | "two-level" => {
                let base = match cfg.deflation_base.trim().to_ascii_lowercase().as_str() {
                    "block_jacobi" | "block-jacobi" | "bj" => BaseKind::BlockJacobi,
                    "chebyshev" | "cheb" | "matrix_free_chebyshev" | "matrix-free-chebyshev" => {
                        BaseKind::Chebyshev
                    }
                    "schwarz" | "additive_schwarz" | "additive-schwarz" | "as" => {
                        BaseKind::Schwarz
                    }
                    other => panic!(
                        "solver.deflation_base='{}' は未対応です。block_jacobi / chebyshev / schwarz を指定してください。",
                        other
                    ),
                };
                (base, true)
            }
            other => panic!(
                "solver.preconditioner='{}' は未対応です。block_jacobi / chebyshev / schwarz / deflation を指定してください。",
                other
            ),
        };

        let (d_diag, chebyshev, schwarz, base_desc) = match base_kind {
            BaseKind::BlockJacobi => {
                let diag = build_block_jacobi(
                    d_nodes,
                    d_elements,
                    d_bc_mask,
                    num_nodes,
                    num_elements,
                    youngs_modulus,
                    poissons_ratio,
                );
                (Some(diag), None, None, "Block-Jacobi(3x3)".to_string())
            }
            BaseKind::Chebyshev => {
                let data = build_chebyshev(
                    cfg,
                    bc_mask,
                    d_nodes,
                    d_elements,
                    d_bc_mask,
                    num_nodes,
                    num_elements,
                    youngs_modulus,
                    poissons_ratio,
                );
                let desc = format!(
                    "Matrix-Free Chebyshev(degree={}, lambda=[{:.3e},{:.3e}], BJ-scaled)",
                    data.degree, data.lambda_min, data.lambda_max
                );
                (None, Some(data), None, desc)
            }
            BaseKind::Schwarz => {
                let data = build_schwarz(
                    nodes,
                    elements,
                    bc_mask,
                    num_nodes,
                    num_elements,
                    youngs_modulus,
                    poissons_ratio,
                    cfg.schwarz_core_nodes,
                    cfg.schwarz_overlap_nodes,
                    cfg.schwarz_diagonal_shift,
                );
                (
                    None,
                    None,
                    Some(data),
                    format!(
                        "Additive-Schwarz(RCM core={}, overlap={})",
                        cfg.schwarz_core_nodes, cfg.schwarz_overlap_nodes
                    ),
                )
            }
        };

        let deflation = if use_deflation {
            Some(build_deflation(
                nodes,
                elements,
                bc_mask,
                d_nodes,
                d_elements,
                d_bc_mask,
                num_nodes,
                num_elements,
                youngs_modulus,
                poissons_ratio,
                &cfg.deflation_basis,
            ))
        } else {
            None
        };

        let description = if let Some(ref d) = deflation {
            format!("{} + Deflation({},{})", base_desc, d.basis_name, d.dim)
        } else {
            base_desc
        };

        println!("  - 前処理: {}", description);

        Self {
            base_kind,
            d_diag,
            chebyshev,
            schwarz,
            deflation,
            description,
        }
    }

    pub fn description(&self) -> &str {
        &self.description
    }

    pub fn chebyshev_bounds(&self) -> Option<(f64, f64)> {
        self.chebyshev
            .as_ref()
            .map(|c| (c.lambda_min, c.lambda_max))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        src: &CudaBuffer<f64>,
        dst: &CudaBuffer<f64>,
        d_bc_mask: &CudaBuffer<i32>,
        d_nodes: &CudaBuffer<f64>,
        d_elements: &CudaBuffer<i32>,
        num_nodes: usize,
        num_elements: usize,
        youngs_modulus: f64,
        poissons_ratio: f64,
    ) {
        match self.base_kind {
            BaseKind::BlockJacobi => unsafe {
                launch_apply_block_diag(
                    dst.as_mut_ptr(),
                    src.as_ptr(),
                    self.d_diag.as_ref().unwrap().as_ptr(),
                    d_bc_mask.as_ptr(),
                    num_nodes as i32,
                    std::ptr::null_mut(),
                );
            },
            BaseKind::Chebyshev => {
                apply_chebyshev(
                    self.chebyshev.as_ref().unwrap(),
                    src,
                    dst,
                    d_bc_mask,
                    d_nodes,
                    d_elements,
                    num_nodes,
                    num_elements,
                    youngs_modulus,
                    poissons_ratio,
                );
            }
            BaseKind::Schwarz => {
                let s = self.schwarz.as_ref().unwrap();
                dst.zero();
                unsafe {
                    launch_apply_schwarz_cholesky(
                        dst.as_mut_ptr(),
                        src.as_ptr(),
                        s.d_chol.as_ptr(),
                        s.d_patch_start.as_ptr(),
                        s.d_patch_count.as_ptr(),
                        s.d_weight.as_ptr(),
                        s.d_workspace.as_mut_ptr(),
                        d_bc_mask.as_ptr(),
                        s.num_patches as i32,
                        s.max_patch_dofs as i32,
                        std::ptr::null_mut(),
                    );
                }
            }
        }

        if let Some(ref d) = self.deflation {
            unsafe {
                launch_project_basis(
                    d.d_basis.as_ptr(),
                    src.as_ptr(),
                    d.d_coeff.as_mut_ptr(),
                    d.dim as i32,
                    src.len() as i32,
                    std::ptr::null_mut(),
                );
                launch_small_dense_matvec(
                    d.d_coarse_inv.as_ptr(),
                    d.d_coeff.as_ptr(),
                    d.d_alpha.as_mut_ptr(),
                    d.dim as i32,
                    std::ptr::null_mut(),
                );
                launch_add_basis_combination(
                    dst.as_mut_ptr(),
                    d.d_basis.as_ptr(),
                    d.d_alpha.as_ptr(),
                    d_bc_mask.as_ptr(),
                    d.dim as i32,
                    src.len() as i32,
                    std::ptr::null_mut(),
                );
            }
        }
    }
}

fn build_block_jacobi(
    d_nodes: &CudaBuffer<f64>,
    d_elements: &CudaBuffer<i32>,
    d_bc_mask: &CudaBuffer<i32>,
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
) -> CudaBuffer<f64> {
    println!("  - Block-Jacobi (3x3) 前処理を構築中...");
    let d_diag = CudaBuffer::<f64>::new(num_nodes * 9);
    unsafe {
        launch_compute_block_diag_tet10(
            d_nodes.as_ptr(),
            d_elements.as_ptr(),
            d_diag.as_mut_ptr(),
            num_elements as i32,
            youngs_modulus,
            poissons_ratio,
            std::ptr::null_mut(),
        );
        launch_invert_block_diag(
            d_diag.as_mut_ptr(),
            d_bc_mask.as_ptr(),
            num_nodes as i32,
            std::ptr::null_mut(),
        );
    }

    let h = d_diag.to_vec();
    let mut nonsymmetric = 0usize;
    let mut non_spd = 0usize;
    let mut max_symmetry_rel = 0.0f64;
    for node in 0..num_nodes {
        let o = node * 9;
        let m = &h[o..o + 9];
        let scale = m.iter().fold(0.0f64, |a, &v| a.max(v.abs())).max(1.0e-300);
        let sym = (m[1] - m[3])
            .abs()
            .max((m[2] - m[6]).abs())
            .max((m[5] - m[7]).abs())
            / scale;
        max_symmetry_rel = max_symmetry_rel.max(sym);
        if sym > 1.0e-10 {
            nonsymmetric += 1;
        }
        let m1 = m[0];
        let m2 = m[0] * m[4] - m[1] * m[3];
        let det = m[0] * (m[4] * m[8] - m[5] * m[7])
            - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]);
        if !(m1.is_finite() && m2.is_finite() && det.is_finite() && m1 > 0.0 && m2 > 0.0 && det > 0.0) {
            non_spd += 1;
        }
    }
    println!(
        "    前処理診断: non-SPD blocks={}, non-symmetric blocks={}, max symmetry rel={:.3e}",
        non_spd, nonsymmetric, max_symmetry_rel
    );
    d_diag
}

fn gpu_norm_masked_local(
    d_v: &CudaBuffer<f64>,
    d_mask: &CudaBuffer<i32>,
    d_scalar: &CudaBuffer<f64>,
) -> f64 {
    d_scalar.zero();
    unsafe {
        launch_dot_product(
            d_v.as_ptr(),
            d_v.as_ptr(),
            d_mask.as_ptr(),
            d_scalar.as_mut_ptr(),
            d_v.len() as i32,
            std::ptr::null_mut(),
        );
    }
    d_scalar.to_vec()[0].max(0.0).sqrt()
}

#[allow(clippy::too_many_arguments)]
fn estimate_ba_lambda_max(
    d_diag: &CudaBuffer<f64>,
    bc_mask: &[i32],
    d_nodes: &CudaBuffer<f64>,
    d_elements: &CudaBuffer<i32>,
    d_bc_mask: &CudaBuffer<i32>,
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
    iterations: usize,
) -> (f64, f64) {
    let num_dofs = num_nodes * 3;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut h_v = vec![0.0f64; num_dofs];
    let mut norm2 = 0.0f64;
    for i in 0..num_dofs {
        if bc_mask[i] != 0 {
            continue;
        }
        // Deterministic xorshift64* vector: no RNG dependency and reproducible setup.
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let v = 2.0 * u - 1.0;
        h_v[i] = v;
        norm2 += v * v;
    }
    if !(norm2.is_finite() && norm2 > 0.0) {
        panic!("Chebyshev power iteration: free DOF initial vector is zero");
    }
    let inv_norm = 1.0 / norm2.sqrt();
    for v in &mut h_v {
        *v *= inv_norm;
    }

    let d_v = CudaBuffer::from_slice(&h_v);
    let d_av = CudaBuffer::<f64>::new(num_dofs);
    let d_w = CudaBuffer::<f64>::new(num_dofs);
    let d_scalar = CudaBuffer::<f64>::new(1);

    let mut lambda_max_seen = 0.0f64;
    let mut previous = 0.0f64;
    let mut final_change = f64::INFINITY;
    for _ in 0..iterations {
        d_av.zero();
        unsafe {
            launch_matrix_free_matvec_tet10(
                d_nodes.as_ptr(),
                d_elements.as_ptr(),
                d_v.as_ptr(),
                d_av.as_mut_ptr(),
                d_bc_mask.as_ptr(),
                num_elements as i32,
                youngs_modulus,
                poissons_ratio,
                std::ptr::null_mut(),
            );
            launch_apply_block_diag(
                d_w.as_mut_ptr(),
                d_av.as_ptr(),
                d_diag.as_ptr(),
                d_bc_mask.as_ptr(),
                num_nodes as i32,
                std::ptr::null_mut(),
            );
        }

        // B*A is similar to the SPD matrix B^(1/2) A B^(1/2).  Power iteration
        // therefore converges to its largest positive eigenvalue.  The norm ratio
        // is used instead of an Euclidean Rayleigh quotient because B*A itself is
        // not Euclidean-symmetric.
        let norm_w = gpu_norm_masked_local(&d_w, d_bc_mask, &d_scalar);
        if !(norm_w.is_finite() && norm_w > 0.0) {
            panic!("Chebyshev power iteration failed: ||B*A*v||={:.6e}", norm_w);
        }
        lambda_max_seen = lambda_max_seen.max(norm_w);
        if previous > 0.0 {
            final_change = (norm_w - previous).abs() / norm_w.max(1.0e-300);
        }
        previous = norm_w;
        unsafe {
            launch_scaled_copy_masked(
                d_v.as_mut_ptr(),
                d_w.as_ptr(),
                d_bc_mask.as_ptr(),
                1.0 / norm_w,
                num_dofs as i32,
                std::ptr::null_mut(),
            );
        }
    }
    (lambda_max_seen, final_change)
}

#[allow(clippy::too_many_arguments)]
fn build_chebyshev(
    cfg: &SolverConfig,
    bc_mask: &[i32],
    d_nodes: &CudaBuffer<f64>,
    d_elements: &CudaBuffer<i32>,
    d_bc_mask: &CudaBuffer<i32>,
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
) -> ChebyshevData {
    assert!(cfg.chebyshev_degree >= 1, "solver.chebyshev_degree must be >= 1");
    assert!(
        cfg.chebyshev_lambda_min_ratio > 0.0 && cfg.chebyshev_lambda_min_ratio < 1.0,
        "solver.chebyshev_lambda_min_ratio must be in (0,1)"
    );
    assert!(
        cfg.chebyshev_lambda_max_safety >= 1.0,
        "solver.chebyshev_lambda_max_safety must be >= 1"
    );

    let setup_start = Instant::now();
    println!(
        "  - Matrix-Free Chebyshev 前処理を構築中: degree={}, inner scaling=Block-Jacobi(3x3)",
        cfg.chebyshev_degree
    );
    let d_diag = build_block_jacobi(
        d_nodes,
        d_elements,
        d_bc_mask,
        num_nodes,
        num_elements,
        youngs_modulus,
        poissons_ratio,
    );

    let lambda_max = if cfg.chebyshev_lambda_max > 0.0 {
        println!(
            "    Chebyshev lambda_max: manual {:.6e}",
            cfg.chebyshev_lambda_max
        );
        cfg.chebyshev_lambda_max
    } else {
        assert!(
            cfg.chebyshev_power_iterations >= 2,
            "solver.chebyshev_power_iterations must be >= 2 for automatic lambda_max"
        );
        let (estimate, change) = estimate_ba_lambda_max(
            &d_diag,
            bc_mask,
            d_nodes,
            d_elements,
            d_bc_mask,
            num_nodes,
            num_elements,
            youngs_modulus,
            poissons_ratio,
            cfg.chebyshev_power_iterations,
        );
        let upper = estimate * cfg.chebyshev_lambda_max_safety;
        println!(
            "    Chebyshev lambda_max: power({})={:.6e}, final-change={:.3e}, safety={:.3} -> {:.6e}",
            cfg.chebyshev_power_iterations,
            estimate,
            change,
            cfg.chebyshev_lambda_max_safety,
            upper
        );
        if change > 2.0e-2 {
            println!(
                "    ⚠️ lambda_max power iteration の最終変化率が2%を超えています。power_iterations または safety を増やすことを推奨します。"
            );
        }
        upper
    };

    let lambda_min = if cfg.chebyshev_lambda_min > 0.0 {
        println!(
            "    Chebyshev lambda_min: manual {:.6e}",
            cfg.chebyshev_lambda_min
        );
        cfg.chebyshev_lambda_min
    } else {
        let lower = lambda_max * cfg.chebyshev_lambda_min_ratio;
        println!(
            "    Chebyshev lambda_min: {:.3} * lambda_max = {:.6e}",
            cfg.chebyshev_lambda_min_ratio,
            lower
        );
        lower
    };

    if !(lambda_min.is_finite()
        && lambda_max.is_finite()
        && lambda_min > 0.0
        && lambda_max > lambda_min)
    {
        panic!(
            "Chebyshev spectral bounds are invalid: lambda_min={:.6e}, lambda_max={:.6e}",
            lambda_min, lambda_max
        );
    }

    let num_dofs = num_nodes * 3;
    let work_bytes = 4usize * num_dofs * std::mem::size_of::<f64>();
    println!(
        "    Chebyshev spectrum(B*A): [{:.6e}, {:.6e}], work vectors={:.1} MiB",
        lambda_min,
        lambda_max,
        work_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "    ※ degree={} は前処理1回あたり {} 回の追加 Matrix-Free A*x を実行します。",
        cfg.chebyshev_degree,
        cfg.chebyshev_degree.saturating_sub(1)
    );
    let d_residual = CudaBuffer::<f64>::new(num_dofs);
    let d_z = CudaBuffer::<f64>::new(num_dofs);
    let d_direction = CudaBuffer::<f64>::new(num_dofs);
    let d_adirection = CudaBuffer::<f64>::new(num_dofs);
    println!(
        "    Chebyshev setup time: {:.3} s",
        setup_start.elapsed().as_secs_f64()
    );

    ChebyshevData {
        d_diag,
        d_residual,
        d_z,
        d_direction,
        d_adirection,
        degree: cfg.chebyshev_degree,
        lambda_min,
        lambda_max,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_chebyshev(
    c: &ChebyshevData,
    src: &CudaBuffer<f64>,
    dst: &CudaBuffer<f64>,
    d_bc_mask: &CudaBuffer<i32>,
    d_nodes: &CudaBuffer<f64>,
    d_elements: &CudaBuffer<i32>,
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
) {
    let num_dofs = num_nodes * 3;
    let theta = 0.5 * (c.lambda_max + c.lambda_min);
    let delta = 0.5 * (c.lambda_max - c.lambda_min);
    let mut alpha = 1.0 / theta;

    // Stage 0: x_1 = alpha_0 * B*r_0, starting from x_0=0.
    unsafe {
        launch_scaled_copy_masked(
            c.d_residual.as_mut_ptr(),
            src.as_ptr(),
            d_bc_mask.as_ptr(),
            1.0,
            num_dofs as i32,
            std::ptr::null_mut(),
        );
        launch_apply_block_diag(
            c.d_z.as_mut_ptr(),
            c.d_residual.as_ptr(),
            c.d_diag.as_ptr(),
            d_bc_mask.as_ptr(),
            num_nodes as i32,
            std::ptr::null_mut(),
        );
        launch_scaled_copy_masked(
            c.d_direction.as_mut_ptr(),
            c.d_z.as_ptr(),
            d_bc_mask.as_ptr(),
            alpha,
            num_dofs as i32,
            std::ptr::null_mut(),
        );
        launch_scaled_copy_masked(
            dst.as_mut_ptr(),
            c.d_direction.as_ptr(),
            d_bc_mask.as_ptr(),
            1.0,
            num_dofs as i32,
            std::ptr::null_mut(),
        );
    }

    // Fixed-degree Chebyshev semi-iteration.  All coefficients depend only on
    // the setup-time spectral interval, so repeated calls are the same linear
    // operator, as required by PCG.
    for _stage in 1..c.degree {
        c.d_adirection.zero();
        unsafe {
            launch_matrix_free_matvec_tet10(
                d_nodes.as_ptr(),
                d_elements.as_ptr(),
                c.d_direction.as_ptr(),
                c.d_adirection.as_mut_ptr(),
                d_bc_mask.as_ptr(),
                num_elements as i32,
                youngs_modulus,
                poissons_ratio,
                std::ptr::null_mut(),
            );
            launch_axpy_masked(
                c.d_residual.as_mut_ptr(),
                c.d_adirection.as_ptr(),
                d_bc_mask.as_ptr(),
                -1.0,
                num_dofs as i32,
                std::ptr::null_mut(),
            );
            launch_apply_block_diag(
                c.d_z.as_mut_ptr(),
                c.d_residual.as_ptr(),
                c.d_diag.as_ptr(),
                d_bc_mask.as_ptr(),
                num_nodes as i32,
                std::ptr::null_mut(),
            );
        }

        let beta = (0.5 * delta * alpha).powi(2);
        let next_alpha = 1.0 / (theta - beta / alpha);
        if !(beta.is_finite() && next_alpha.is_finite() && next_alpha > 0.0) {
            panic!(
                "Chebyshev recurrence breakdown: alpha={:.6e}, beta={:.6e}, next_alpha={:.6e}",
                alpha, beta, next_alpha
            );
        }
        unsafe {
            launch_chebyshev_direction(
                c.d_direction.as_mut_ptr(),
                c.d_z.as_ptr(),
                d_bc_mask.as_ptr(),
                next_alpha,
                beta,
                num_dofs as i32,
                std::ptr::null_mut(),
            );
            launch_axpy_masked(
                dst.as_mut_ptr(),
                c.d_direction.as_ptr(),
                d_bc_mask.as_ptr(),
                1.0,
                num_dofs as i32,
                std::ptr::null_mut(),
            );
        }
        alpha = next_alpha;
    }
}

fn patch_bounds(pid: usize, core: usize, overlap: usize, num_nodes: usize) -> (usize, usize) {
    let core_start = pid * core;
    let core_end = ((pid + 1) * core).min(num_nodes);
    (core_start.saturating_sub(overlap), (core_end + overlap).min(num_nodes))
}

fn patches_containing_node(
    node: usize,
    core: usize,
    overlap: usize,
    num_nodes: usize,
    num_patches: usize,
) -> Vec<usize> {
    let center = (node / core).min(num_patches.saturating_sub(1));
    let radius = overlap / core + 2;
    let lo = center.saturating_sub(radius);
    let hi = (center + radius).min(num_patches.saturating_sub(1));
    let mut out = Vec::with_capacity(2 * radius + 1);
    for p in lo..=hi {
        let (s, e) = patch_bounds(p, core, overlap, num_nodes);
        if node >= s && node < e {
            out.push(p);
        }
    }
    out
}

fn cholesky_in_place(a: &mut [f64], n: usize) -> bool {
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1.0e-30 {
                    return false;
                }
                a[i * n + i] = sum.sqrt();
            } else {
                let d = a[j * n + j];
                if !d.is_finite() || d <= 0.0 {
                    return false;
                }
                a[i * n + j] = sum / d;
            }
        }
        for j in (i + 1)..n {
            a[i * n + j] = 0.0;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn build_schwarz(
    nodes: &[f64],
    elements: &[i32],
    bc_mask: &[i32],
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
    core_nodes: usize,
    overlap_nodes: usize,
    diagonal_shift_rel: f64,
) -> SchwarzData {
    assert!(core_nodes > 0, "solver.schwarz_core_nodes must be > 0");
    assert!(diagonal_shift_rel >= 0.0, "solver.schwarz_diagonal_shift must be >= 0");

    let setup_start = Instant::now();
    let num_patches = (num_nodes + core_nodes - 1) / core_nodes;
    let mut starts = vec![0i32; num_patches];
    let mut counts = vec![0i32; num_patches];
    let mut max_patch_nodes = 0usize;
    for p in 0..num_patches {
        let (s, e) = patch_bounds(p, core_nodes, overlap_nodes, num_nodes);
        starts[p] = s as i32;
        counts[p] = (e - s) as i32;
        max_patch_nodes = max_patch_nodes.max(e - s);
    }
    let max_patch_dofs = max_patch_nodes * 3;
    let matrix_entries = num_patches
        .checked_mul(max_patch_dofs)
        .and_then(|v| v.checked_mul(max_patch_dofs))
        .expect("Schwarz matrix size overflow");
    let matrix_bytes = matrix_entries * std::mem::size_of::<f64>();
    println!(
        "  - Additive Schwarz 構築中: patches={}, core={} nodes, overlap={} nodes, max local DOF={}",
        num_patches, core_nodes, overlap_nodes, max_patch_dofs
    );
    println!(
        "    局所Cholesky格納量: {:.1} MiB (RCM連続区間ベース)",
        matrix_bytes as f64 / (1024.0 * 1024.0)
    );
    if matrix_bytes > 2usize * 1024 * 1024 * 1024 {
        println!("    ⚠️ Schwarz局所行列が2 GiBを超えます。core/overlapを小さくすることを推奨します。");
    }

    let mut mats = vec![0.0f64; matrix_entries];

    // Assemble each element stiffness only once, then add its principal-submatrix
    // contributions to every RCM-overlap patch touched by the element.
    for elem in 0..num_elements {
        if elem > 0 && elem % 10000 == 0 {
            println!("    Schwarz assembly: {}/{} elements", elem, num_elements);
        }
        let conn = &elements[elem * 10..elem * 10 + 10];
        let ke = tet10_element_stiffness(nodes, conn, youngs_modulus, poissons_ratio)
            .unwrap_or_else(|e| panic!("Schwarz element {} stiffness failed: {}", elem, e));

        let mut candidate_patches: Vec<usize> = Vec::with_capacity(20);
        for &nid_i32 in conn {
            let nid = nid_i32 as usize;
            for p in patches_containing_node(nid, core_nodes, overlap_nodes, num_nodes, num_patches) {
                if !candidate_patches.contains(&p) {
                    candidate_patches.push(p);
                }
            }
        }

        for p in candidate_patches {
            let start = starts[p] as usize;
            let end = start + counts[p] as usize;
            let mat_base = p * max_patch_dofs * max_patch_dofs;
            for a in 0..10 {
                let na = conn[a] as usize;
                if na < start || na >= end {
                    continue;
                }
                let la0 = (na - start) * 3;
                for b in 0..10 {
                    let nb = conn[b] as usize;
                    if nb < start || nb >= end {
                        continue;
                    }
                    let lb0 = (nb - start) * 3;
                    for da in 0..3 {
                        for db in 0..3 {
                            let la = la0 + da;
                            let lb = lb0 + db;
                            mats[mat_base + la * max_patch_dofs + lb] +=
                                ke[(a * 3 + da) * 30 + (b * 3 + db)];
                        }
                    }
                }
            }
        }
    }

    let mut overlap_count = vec![0usize; num_nodes];
    for p in 0..num_patches {
        let s = starts[p] as usize;
        let e = s + counts[p] as usize;
        for n in s..e {
            overlap_count[n] += 1;
        }
    }
    let mut dof_weight = vec![0.0f64; num_nodes * 3];
    for n in 0..num_nodes {
        let w = if overlap_count[n] > 0 {
            1.0 / (overlap_count[n] as f64).sqrt()
        } else {
            1.0
        };
        for d in 0..3 {
            dof_weight[n * 3 + d] = if bc_mask[n * 3 + d] == 0 { w } else { 0.0 };
        }
    }

    let mut stabilization_count = 0usize;
    let mut max_used_shift = 0.0f64;
    for p in 0..num_patches {
        let start = starts[p] as usize;
        let n = counts[p] as usize * 3;
        let base = p * max_patch_dofs * max_patch_dofs;
        let mut original = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                original[i * n + j] = mats[base + i * max_patch_dofs + j];
            }
        }

        // Symmetrize roundoff and impose identity on constrained local DOFs.
        for i in 0..n {
            for j in 0..i {
                let v = 0.5 * (original[i * n + j] + original[j * n + i]);
                original[i * n + j] = v;
                original[j * n + i] = v;
            }
        }
        for i in 0..n {
            let gdof = start * 3 + i;
            if bc_mask[gdof] != 0 {
                for j in 0..n {
                    original[i * n + j] = 0.0;
                    original[j * n + i] = 0.0;
                }
                original[i * n + i] = 1.0;
            }
        }

        let mut diag_scale = 0.0f64;
        let mut diag_count = 0usize;
        for i in 0..n {
            let gdof = start * 3 + i;
            if bc_mask[gdof] == 0 && original[i * n + i] > 0.0 {
                diag_scale += original[i * n + i];
                diag_count += 1;
            }
        }
        diag_scale = if diag_count > 0 {
            diag_scale / diag_count as f64
        } else {
            1.0
        };

        let mut factored: Option<Vec<f64>> = None;
        let mut used_shift = 0.0f64;
        for attempt in 0..7 {
            let rel = if attempt == 0 {
                0.0
            } else {
                diagonal_shift_rel.max(1.0e-14) * 10.0f64.powi((attempt - 1) as i32)
            };
            let shift = rel * diag_scale;
            let mut a = original.clone();
            if shift > 0.0 {
                for i in 0..n {
                    let gdof = start * 3 + i;
                    if bc_mask[gdof] == 0 {
                        a[i * n + i] += shift;
                    }
                }
            }
            if cholesky_in_place(&mut a, n) {
                factored = Some(a);
                used_shift = shift;
                if attempt > 0 {
                    stabilization_count += 1;
                }
                break;
            }
        }
        let l = factored.unwrap_or_else(|| {
            panic!(
                "Schwarz patch {} (start={}, local_dof={}) Cholesky factorization failed",
                p, start, n
            )
        });
        max_used_shift = max_used_shift.max(used_shift);
        for i in 0..n {
            for j in 0..=i {
                mats[base + i * max_patch_dofs + j] = l[i * n + j];
            }
            for j in (i + 1)..max_patch_dofs {
                mats[base + i * max_patch_dofs + j] = 0.0;
            }
        }
    }

    println!(
        "    Schwarz Cholesky完了: stabilized patches={}, max absolute shift={:.3e}",
        stabilization_count, max_used_shift
    );
    println!("    ※ Schwarz overlap はRCM番号上の連続区間です。効果は core/overlap 設定に依存します。");
    println!("    Schwarz setup time: {:.3} s", setup_start.elapsed().as_secs_f64());

    SchwarzData {
        d_chol: CudaBuffer::from_slice(&mats),
        d_patch_start: CudaBuffer::from_slice(&starts),
        d_patch_count: CudaBuffer::from_slice(&counts),
        d_weight: CudaBuffer::from_slice(&dof_weight),
        d_workspace: CudaBuffer::<f64>::new(num_patches * max_patch_dofs),
        num_patches,
        max_patch_dofs,
    }
}

fn dot_host(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn orthonormalize_candidates(mut candidates: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut v in candidates.drain(..) {
        for _pass in 0..2 {
            for q in &basis {
                let c = dot_host(&v, q);
                for i in 0..v.len() {
                    v[i] -= c * q[i];
                }
            }
        }
        let nrm = dot_host(&v, &v).sqrt();
        if nrm.is_finite() && nrm > 1.0e-10 {
            for x in &mut v {
                *x /= nrm;
            }
            basis.push(v);
        }
    }
    basis
}

fn build_deflation_basis(
    nodes: &[f64],
    bc_mask: &[i32],
    num_nodes: usize,
    basis_type: &str,
) -> (Vec<Vec<f64>>, String) {
    let n = num_nodes * 3;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    for node in 0..num_nodes {
        cx += nodes[node * 3];
        cy += nodes[node * 3 + 1];
        cz += nodes[node * 3 + 2];
    }
    cx /= num_nodes.max(1) as f64;
    cy /= num_nodes.max(1) as f64;
    cz /= num_nodes.max(1) as f64;
    let mut scale = 0.0f64;
    for node in 0..num_nodes {
        let x = nodes[node * 3] - cx;
        let y = nodes[node * 3 + 1] - cy;
        let z = nodes[node * 3 + 2] - cz;
        scale = scale.max((x * x + y * y + z * z).sqrt());
    }
    scale = scale.max(1.0e-12);

    let kind = basis_type.trim().to_ascii_lowercase();
    let mut candidates: Vec<Vec<f64>> = Vec::new();
    match kind.as_str() {
        "rigid" | "rigid_body" | "rigid-body" => {
            for mode in 0..6 {
                let mut v = vec![0.0f64; n];
                for node in 0..num_nodes {
                    let x = (nodes[node * 3] - cx) / scale;
                    let y = (nodes[node * 3 + 1] - cy) / scale;
                    let z = (nodes[node * 3 + 2] - cz) / scale;
                    let val = match mode {
                        0 => [1.0, 0.0, 0.0],
                        1 => [0.0, 1.0, 0.0],
                        2 => [0.0, 0.0, 1.0],
                        3 => [0.0, -z, y],
                        4 => [z, 0.0, -x],
                        _ => [-y, x, 0.0],
                    };
                    for d in 0..3 {
                        let gdof = node * 3 + d;
                        if bc_mask[gdof] == 0 {
                            v[gdof] = val[d];
                        }
                    }
                }
                candidates.push(v);
            }
        }
        "linear" | "polynomial" => {
            // 3 translations + 9 component-wise first-order coordinate fields.
            for mode in 0..12 {
                let mut v = vec![0.0f64; n];
                for node in 0..num_nodes {
                    let q = [
                        (nodes[node * 3] - cx) / scale,
                        (nodes[node * 3 + 1] - cy) / scale,
                        (nodes[node * 3 + 2] - cz) / scale,
                    ];
                    if mode < 3 {
                        let gdof = node * 3 + mode;
                        if bc_mask[gdof] == 0 {
                            v[gdof] = 1.0;
                        }
                    } else {
                        let k = mode - 3;
                        let comp = k / 3;
                        let coord = k % 3;
                        let gdof = node * 3 + comp;
                        if bc_mask[gdof] == 0 {
                            v[gdof] = q[coord];
                        }
                    }
                }
                candidates.push(v);
            }
        }
        other => panic!(
            "solver.deflation_basis='{}' は未対応です。rigid または linear を指定してください。",
            other
        ),
    }

    let basis = orthonormalize_candidates(candidates);
    (basis, kind)
}

fn invert_spd(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = a.to_vec();
    if !cholesky_in_place(&mut l, n) {
        return None;
    }
    let mut inv = vec![0.0f64; n * n];
    let mut y = vec![0.0f64; n];
    let mut x = vec![0.0f64; n];
    for col in 0..n {
        y.fill(0.0);
        x.fill(0.0);
        for i in 0..n {
            let mut rhs = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                rhs -= l[i * n + k] * y[k];
            }
            y[i] = rhs / l[i * n + i];
        }
        for ii in (0..n).rev() {
            let mut rhs = y[ii];
            for k in (ii + 1)..n {
                rhs -= l[k * n + ii] * x[k];
            }
            x[ii] = rhs / l[ii * n + ii];
        }
        for i in 0..n {
            inv[i * n + col] = x[i];
        }
    }
    Some(inv)
}

#[allow(clippy::too_many_arguments)]
fn build_deflation(
    nodes: &[f64],
    elements: &[i32],
    bc_mask: &[i32],
    d_nodes: &CudaBuffer<f64>,
    d_elements: &CudaBuffer<i32>,
    d_bc_mask: &CudaBuffer<i32>,
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
    basis_type: &str,
) -> DeflationData {
    let setup_start = Instant::now();
    let num_dofs = num_nodes * 3;
    let (basis, basis_name) = build_deflation_basis(nodes, bc_mask, num_nodes, basis_type);
    let m = basis.len();
    assert!(m > 0 && m <= 32, "deflation basis dimension must be 1..=32, got {}", m);
    println!(
        "  - Deflation coarse space 構築中: basis='{}', independent modes={}",
        basis_name, m
    );

    let mut coarse = vec![0.0f64; m * m];
    for j in 0..m {
        let d_q = CudaBuffer::from_slice(&basis[j]);
        let d_aq = CudaBuffer::<f64>::new(num_dofs);
        unsafe {
            launch_matrix_free_matvec_tet10(
                d_nodes.as_ptr(),
                d_elements.as_ptr(),
                d_q.as_ptr(),
                d_aq.as_mut_ptr(),
                d_bc_mask.as_ptr(),
                num_elements as i32,
                youngs_modulus,
                poissons_ratio,
                std::ptr::null_mut(),
            );
        }
        let aq = d_aq.to_vec();
        for i in 0..m {
            coarse[i * m + j] = dot_host(&basis[i], &aq);
        }
    }
    for i in 0..m {
        for j in 0..i {
            let v = 0.5 * (coarse[i * m + j] + coarse[j * m + i]);
            coarse[i * m + j] = v;
            coarse[j * m + i] = v;
        }
    }

    let mut diag_min = f64::INFINITY;
    let mut diag_max = 0.0f64;
    for i in 0..m {
        diag_min = diag_min.min(coarse[i * m + i]);
        diag_max = diag_max.max(coarse[i * m + i]);
    }
    let coarse_inv = invert_spd(&coarse, m).unwrap_or_else(|| {
        panic!(
            "Deflation coarse matrix Z^T A Z is not SPD (basis='{}', dim={}). Try another basis.",
            basis_name, m
        )
    });
    println!(
        "    coarse matrix SPD: diag range [{:.3e}, {:.3e}]",
        diag_min, diag_max
    );

    let mut flat = Vec::with_capacity(m * num_dofs);
    for q in &basis {
        flat.extend_from_slice(q);
    }
    println!(
        "    coarse basis GPU memory: {:.1} MiB",
        (flat.len() * std::mem::size_of::<f64>()) as f64 / (1024.0 * 1024.0)
    );
    println!("    Deflation setup time: {:.3} s", setup_start.elapsed().as_secs_f64());

    // `elements` is intentionally accepted here to make the setup signature
    // explicit about the operator it represents and to guard accidental misuse.
    let _ = elements;

    DeflationData {
        d_basis: CudaBuffer::from_slice(&flat),
        d_coarse_inv: CudaBuffer::from_slice(&coarse_inv),
        d_coeff: CudaBuffer::<f64>::new(m),
        d_alpha: CudaBuffer::<f64>::new(m),
        dim: m,
        basis_name,
    }
}
