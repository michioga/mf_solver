// src/fem/matrix_free_solver.rs
use crate::config::SolverConfig;
use crate::cuda::buffer::CudaBuffer;
use crate::cuda::ffi::*;
use crate::fem::preconditioner::GpuPreconditioner;

#[derive(Debug, Clone, Copy)]
pub struct SolveStats {
    pub iterations: usize,
    pub converged: bool,
    pub final_relative_residual: f64,
    pub initial_residual_norm: f64,
    pub rhs_norm: f64,
    pub chebyshev_lambda_min: f64,
    pub chebyshev_lambda_max: f64,
}

fn gpu_dot(
    d_a: &CudaBuffer<f64>,
    d_b: &CudaBuffer<f64>,
    d_mask: Option<&CudaBuffer<i32>>,
    d_scalar_buf: &CudaBuffer<f64>,
) -> f64 {
    d_scalar_buf.zero();

    let mask_ptr = match d_mask {
        Some(mask) => mask.as_ptr(),
        None => std::ptr::null(),
    };
    unsafe {
        launch_dot_product(
            d_a.as_ptr(),
            d_b.as_ptr(),
            mask_ptr,
            d_scalar_buf.as_mut_ptr(),
            d_a.len() as i32,
            std::ptr::null_mut(),
        );
    }
    d_scalar_buf.to_vec()[0]
}

pub fn solve_matrix_free_pcg(
    nodes: &[f64],
    elements: &[i32],
    bc_dofs: &[i32],
    bc_values: &[f64],
    rhs_dofs: &[i32],
    rhs_values: &[f64],
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
    solver_cfg: &SolverConfig,
) -> (Vec<f64>, SolveStats) {
    let max_iter = solver_cfg.max_iterations;
    let tol = solver_cfg.tolerance;
    let num_dofs = num_nodes * 3;
    const TRUE_RESIDUAL_INTERVAL: usize = 500;

    let mut bc_mask = vec![0i32; num_dofs];
    for &dof in bc_dofs {
        bc_mask[dof as usize] = 1;
    }

    let mut h_b = vec![0.0f64; num_dofs];
    for i in 0..rhs_dofs.len() {
        h_b[rhs_dofs[i] as usize] += rhs_values[i];
    }

    if bc_values.len() != num_dofs {
        panic!("bc_values の長さが不正です: {} != {}", bc_values.len(), num_dofs);
    }

    // 非ゼロDirichlet条件 u_c = ubar_c は u = ubar + du と分解し、
    // K_ff du_f = f_f - K_fc ubar_c を解く。
    let d_zero_mask = CudaBuffer::<i32>::new(num_dofs);

    let d_nodes = CudaBuffer::from_slice(nodes);
    let d_elements = CudaBuffer::from_slice(elements);
    let d_bc_mask = CudaBuffer::from_slice(&bc_mask);
    let d_x = CudaBuffer::from_slice(bc_values);

    // b_eff = b - K * u_prescribed
    let d_au0 = CudaBuffer::<f64>::new(num_dofs);
    unsafe {
        launch_matrix_free_matvec_tet10(
            d_nodes.as_ptr(), d_elements.as_ptr(), d_x.as_ptr(), d_au0.as_mut_ptr(),
            d_zero_mask.as_ptr(), num_elements as i32, youngs_modulus, poissons_ratio,
            std::ptr::null_mut(),
        );
    }
    let h_au0 = d_au0.to_vec();
    let mut h_b_eff = h_b;
    for i in 0..num_dofs {
        h_b_eff[i] -= h_au0[i];
        if bc_mask[i] != 0 { h_b_eff[i] = 0.0; }
    }

    let d_b = CudaBuffer::from_slice(&h_b_eff);
    let d_r = CudaBuffer::<f64>::new(num_dofs);
    let d_r_true = CudaBuffer::<f64>::new(num_dofs);
    let d_p = CudaBuffer::<f64>::new(num_dofs);
    let d_ap = CudaBuffer::<f64>::new(num_dofs);
    let d_z = CudaBuffer::<f64>::new(num_dofs);
    let d_scalar = CudaBuffer::<f64>::new(1);

    let preconditioner = GpuPreconditioner::build(
        solver_cfg,
        nodes,
        elements,
        &bc_mask,
        &d_nodes,
        &d_elements,
        &d_bc_mask,
        num_nodes,
        num_elements,
        youngs_modulus,
        poissons_ratio,
    );
    let (chebyshev_lambda_min, chebyshev_lambda_max) =
        preconditioner.chebyshev_bounds().unwrap_or((0.0, 0.0));

    println!("    active preconditioner: {}", preconditioner.description());

    // r0 = b_eff, z0 = M^-1 r0, p0 = z0.
    unsafe {
        launch_scaled_copy_masked(
            d_r.as_mut_ptr(), d_b.as_ptr(), d_bc_mask.as_ptr(), 1.0,
            num_dofs as i32, std::ptr::null_mut(),
        );
    }
    preconditioner.apply(
        &d_r,
        &d_z,
        &d_bc_mask,
        &d_nodes,
        &d_elements,
        num_nodes,
        num_elements,
        youngs_modulus,
        poissons_ratio,
    );
    unsafe {
        launch_scaled_copy_masked(
            d_p.as_mut_ptr(), d_z.as_ptr(), d_bc_mask.as_ptr(), 1.0,
            num_dofs as i32, std::ptr::null_mut(),
        );
    }

    let mut gamma = gpu_dot(&d_r, &d_z, Some(&d_bc_mask), &d_scalar);
    let b_norm_raw = gpu_dot(&d_b, &d_b, Some(&d_bc_mask), &d_scalar).sqrt();
    let b_norm = if b_norm_raw < 1e-30 { 1.0 } else { b_norm_raw };

    let initial_residual_norm = gpu_dot(&d_r, &d_r, Some(&d_bc_mask), &d_scalar).sqrt();
    println!(
        "  - GPU Matrix-Free PCG ループ開始 (目標相対残差: {:.1e})...",
        tol
    );
    println!(
        "    初期残差ノルム ||r0|| = {:.12e}, RHSノルム ||b|| = {:.12e}",
        initial_residual_norm, b_norm
    );
    println!(
        "    ※ v9: {}反復ごとに true residual を再計算しますが、通常はKrylov空間をリスタートしません。",
        TRUE_RESIDUAL_INTERVAL
    );

    let mut converged = false;
    let mut iterations = 0usize;
    let mut final_relative_residual = initial_residual_norm / b_norm;

    if initial_residual_norm / b_norm < tol {
        converged = true;
    } else if !(gamma.is_finite() && gamma > 0.0) {
        println!("  ❌ PCG開始不能: r^T M^-1 r = {:.12e}。前処理がSPDでない可能性があります。", gamma);
    } else {
        for iter in 1..=max_iter {
            iterations = iter;
            d_ap.zero();
            unsafe {
                launch_matrix_free_matvec_tet10(
                    d_nodes.as_ptr(),
                    d_elements.as_ptr(),
                    d_p.as_ptr(),
                    d_ap.as_mut_ptr(),
                    d_bc_mask.as_ptr(),
                    num_elements as i32,
                    youngs_modulus,
                    poissons_ratio,
                    std::ptr::null_mut(),
                );
            }

            let p_ap = gpu_dot(&d_p, &d_ap, Some(&d_bc_mask), &d_scalar);
            if !(p_ap.is_finite() && p_ap > 0.0) {
                println!(
                    "  ❌ PCG breakdown @ iter {}: p^T A p = {:.12e} (SPDなら正である必要があります)",
                    iter, p_ap
                );
                break;
            }

            let alpha = gamma / p_ap;
            if !alpha.is_finite() {
                println!("  ❌ PCG breakdown @ iter {}: alpha が非有限値です。", iter);
                break;
            }

            unsafe {
                launch_update_x_r(
                    d_x.as_mut_ptr(),
                    d_r.as_mut_ptr(),
                    d_p.as_ptr(),
                    d_ap.as_ptr(),
                    d_bc_mask.as_ptr(),
                    alpha,
                    num_dofs as i32,
                    std::ptr::null_mut(),
                );
            }
            preconditioner.apply(
                &d_r,
                &d_z,
                &d_bc_mask,
                &d_nodes,
                &d_elements,
                num_nodes,
                num_elements,
                youngs_modulus,
                poissons_ratio,
            );

            let recursive_r_norm = gpu_dot(&d_r, &d_r, Some(&d_bc_mask), &d_scalar).sqrt();
            let recursive_rel = recursive_r_norm / b_norm;
            final_relative_residual = recursive_rel;

            // 定期的に true residual = b_eff - A_ff x_f を別バッファで評価する。
            // v4以前のように500反復ごとに p=z としてKrylov空間を破棄しない。
            let need_true_check = iter % TRUE_RESIDUAL_INTERVAL == 0 || recursive_rel < tol;
            if need_true_check {
                d_ap.zero();
                unsafe {
                    launch_matrix_free_matvec_tet10(
                        d_nodes.as_ptr(),
                        d_elements.as_ptr(),
                        d_x.as_ptr(),
                        d_ap.as_mut_ptr(),
                        d_bc_mask.as_ptr(),
                        num_elements as i32,
                        youngs_modulus,
                        poissons_ratio,
                        std::ptr::null_mut(),
                    );
                    launch_compute_initial_residual(
                        d_r_true.as_mut_ptr(),
                        d_b.as_ptr(),
                        d_ap.as_ptr(),
                        d_bc_mask.as_ptr(),
                        num_dofs as i32,
                        std::ptr::null_mut(),
                    );
                }
                let true_r_norm = gpu_dot(&d_r_true, &d_r_true, Some(&d_bc_mask), &d_scalar).sqrt();
                let true_rel = true_r_norm / b_norm;
                final_relative_residual = true_rel;
                let drift_rel = (recursive_r_norm - true_r_norm).abs() / true_r_norm.max(b_norm * 1.0e-30);

                println!(
                    "    [Iter {:5}] recursive={:.6e}, true={:.6e}, residual-drift={:.3e}",
                    iter, recursive_rel, true_rel, drift_rel
                );

                if true_rel < tol {
                    converged = true;
                    println!("  ✅ GPU PCG反復が {} 回で true residual を満たして収束しました！", iter);
                    break;
                }

                // 再帰残差のドリフトが大きい場合だけ reliable residual replacement を行う。
                // この場合に限りKrylov再始動を許可する。
                if drift_rel > 1.0e-2 {
                    println!("      ↳ residual drift が1%を超えたため reliable restart を実施します。");
                    d_ap.zero();
                    unsafe {
                        launch_matrix_free_matvec_tet10(
                            d_nodes.as_ptr(), d_elements.as_ptr(), d_x.as_ptr(), d_ap.as_mut_ptr(),
                            d_bc_mask.as_ptr(), num_elements as i32, youngs_modulus, poissons_ratio,
                            std::ptr::null_mut(),
                        );
                        launch_compute_initial_residual(
                            d_r.as_mut_ptr(), d_b.as_ptr(), d_ap.as_ptr(), d_bc_mask.as_ptr(),
                            num_dofs as i32, std::ptr::null_mut(),
                        );
                    }
                    preconditioner.apply(
                        &d_r,
                        &d_z,
                        &d_bc_mask,
                        &d_nodes,
                        &d_elements,
                        num_nodes,
                        num_elements,
                        youngs_modulus,
                        poissons_ratio,
                    );
                    gamma = gpu_dot(&d_r, &d_z, Some(&d_bc_mask), &d_scalar);
                    if !(gamma.is_finite() && gamma > 0.0) {
                        println!("  ❌ PCG breakdown after reliable restart: gamma={:.12e}", gamma);
                        break;
                    }
                    unsafe {
                        launch_update_p(
                            d_p.as_mut_ptr(), d_z.as_ptr(), d_bc_mask.as_ptr(), 0.0,
                            num_dofs as i32, std::ptr::null_mut(),
                        );
                    }
                    continue;
                }
            }

            let gamma_new = gpu_dot(&d_r, &d_z, Some(&d_bc_mask), &d_scalar);
            if !(gamma_new.is_finite() && gamma_new > 0.0) {
                println!(
                    "  ❌ PCG breakdown @ iter {}: r^T M^-1 r = {:.12e} (正である必要があります)",
                    iter, gamma_new
                );
                break;
            }
            let beta = gamma_new / gamma;
            if !(beta.is_finite() && beta >= 0.0) {
                println!("  ❌ PCG breakdown @ iter {}: beta = {:.12e}", iter, beta);
                break;
            }
            gamma = gamma_new;

            unsafe {
                launch_update_p(
                    d_p.as_mut_ptr(),
                    d_z.as_ptr(),
                    d_bc_mask.as_ptr(),
                    beta,
                    num_dofs as i32,
                    std::ptr::null_mut(),
                );
            }
        }
    }

    if !converged {
        println!(
            "  ⚠️ PCGは max_iterations={} 以内に目標残差 {:.3e} を達成しませんでした。最終 true/recursive 相対残差={:.6e}",
            max_iter, tol, final_relative_residual
        );
    }

    let stats = SolveStats {
        iterations,
        converged,
        final_relative_residual,
        initial_residual_norm,
        rhs_norm: b_norm,
        chebyshev_lambda_min,
        chebyshev_lambda_max,
    };
    (d_x.to_vec(), stats)
}


fn back_substitute_upper(h: &[Vec<f64>], g: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut y = vec![0.0f64; k];
    for ii in (0..k).rev() {
        let mut rhs = g[ii];
        for j in (ii + 1)..k {
            rhs -= h[ii][j] * y[j];
        }
        let diag = h[ii][ii];
        if !diag.is_finite() || diag.abs() < 1.0e-300 {
            return None;
        }
        y[ii] = rhs / diag;
        if !y[ii].is_finite() {
            return None;
        }
    }
    Some(y)
}

/// Restarted right-preconditioned Flexible GMRES.
///
/// Arnoldi basis V and preconditioned basis Z are stored separately:
///     z_j = M_j^{-1} v_j,  w = A z_j
/// so the implementation remains a genuine FGMRES and can later accept a
/// variable/non-stationary preconditioner (GMG/AMG/inner iterations) without
/// changing the outer Krylov algorithm. M_j is selected from the TOML configuration
/// (Block-Jacobi, Additive Schwarz, or a deflation/two-level coarse correction).
pub fn solve_matrix_free_fgmres(
    nodes: &[f64],
    elements: &[i32],
    bc_dofs: &[i32],
    bc_values: &[f64],
    rhs_dofs: &[i32],
    rhs_values: &[f64],
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
    solver_cfg: &SolverConfig,
) -> (Vec<f64>, SolveStats) {
    let max_iter = solver_cfg.max_iterations;
    let tol = solver_cfg.tolerance;
    let reorthogonalize = solver_cfg.fgmres_reorthogonalize;
    let restart = solver_cfg.fgmres_restart.max(2).min(max_iter.max(2));
    let num_dofs = num_nodes * 3;

    let mut bc_mask = vec![0i32; num_dofs];
    for &dof in bc_dofs {
        bc_mask[dof as usize] = 1;
    }

    let mut h_b = vec![0.0f64; num_dofs];
    for i in 0..rhs_dofs.len() {
        h_b[rhs_dofs[i] as usize] += rhs_values[i];
    }

    if bc_values.len() != num_dofs {
        panic!("bc_values の長さが不正です: {} != {}", bc_values.len(), num_dofs);
    }

    // Same prescribed-displacement split as PCG:
    // u = ubar + du, A_ff du = f_f - A_fc ubar_c.
    let d_zero_mask = CudaBuffer::<i32>::new(num_dofs);
    let d_nodes = CudaBuffer::from_slice(nodes);
    let d_elements = CudaBuffer::from_slice(elements);
    let d_bc_mask = CudaBuffer::from_slice(&bc_mask);
    let d_x = CudaBuffer::from_slice(bc_values);

    let d_au0 = CudaBuffer::<f64>::new(num_dofs);
    unsafe {
        launch_matrix_free_matvec_tet10(
            d_nodes.as_ptr(),
            d_elements.as_ptr(),
            d_x.as_ptr(),
            d_au0.as_mut_ptr(),
            d_zero_mask.as_ptr(),
            num_elements as i32,
            youngs_modulus,
            poissons_ratio,
            std::ptr::null_mut(),
        );
    }
    let h_au0 = d_au0.to_vec();
    let mut h_b_eff = h_b;
    for i in 0..num_dofs {
        h_b_eff[i] -= h_au0[i];
        if bc_mask[i] != 0 {
            h_b_eff[i] = 0.0;
        }
    }

    let d_b = CudaBuffer::from_slice(&h_b_eff);
    let d_scalar = CudaBuffer::<f64>::new(1);

    let preconditioner = GpuPreconditioner::build(
        solver_cfg,
        nodes,
        elements,
        &bc_mask,
        &d_nodes,
        &d_elements,
        &d_bc_mask,
        num_nodes,
        num_elements,
        youngs_modulus,
        poissons_ratio,
    );
    let (chebyshev_lambda_min, chebyshev_lambda_max) =
        preconditioner.chebyshev_bounds().unwrap_or((0.0, 0.0));

    println!("    active preconditioner: {}", preconditioner.description());

    let d_ax = CudaBuffer::<f64>::new(num_dofs);
    let d_r = CudaBuffer::<f64>::new(num_dofs);
    d_ax.zero();
    unsafe {
        launch_matrix_free_matvec_tet10(
            d_nodes.as_ptr(),
            d_elements.as_ptr(),
            d_x.as_ptr(),
            d_ax.as_mut_ptr(),
            d_bc_mask.as_ptr(),
            num_elements as i32,
            youngs_modulus,
            poissons_ratio,
            std::ptr::null_mut(),
        );
        launch_compute_initial_residual(
            d_r.as_mut_ptr(),
            d_b.as_ptr(),
            d_ax.as_ptr(),
            d_bc_mask.as_ptr(),
            num_dofs as i32,
            std::ptr::null_mut(),
        );
    }

    let b_norm_raw = gpu_dot(&d_b, &d_b, Some(&d_bc_mask), &d_scalar).sqrt();
    let b_norm = if b_norm_raw < 1.0e-30 { 1.0 } else { b_norm_raw };
    let initial_residual_norm = gpu_dot(&d_r, &d_r, Some(&d_bc_mask), &d_scalar).sqrt();

    println!(
        "  - GPU Matrix-Free FGMRES({}) ループ開始 (目標相対残差: {:.1e})...",
        restart, tol
    );
    println!(
        "    初期残差ノルム ||r0|| = {:.12e}, RHSノルム ||b|| = {:.12e}",
        initial_residual_norm, b_norm
    );
    println!(
        "    Arnoldi直交化: Modified Gram-Schmidt{}",
        if reorthogonalize { " + 2-pass reorthogonalization" } else { "" }
    );

    let basis_count = 2 * restart + 1; // V: restart+1, Z: restart
    let basis_bytes = basis_count as f64 * num_dofs as f64 * std::mem::size_of::<f64>() as f64;
    println!(
        "    Krylov基底GPUメモリ概算: {:.1} MiB (V={}本, Z={}本)",
        basis_bytes / (1024.0 * 1024.0),
        restart + 1,
        restart
    );
    if basis_bytes > 4.0 * 1024.0 * 1024.0 * 1024.0 {
        println!("    ⚠️ FGMRES基底だけで4 GiBを超えます。restart値とGPUメモリ容量を確認してください。");
    }

    let mut converged = initial_residual_norm / b_norm < tol;
    let mut iterations = 0usize;
    let mut cycle = 0usize;
    let mut final_relative_residual = initial_residual_norm / b_norm;

    if !converged && max_iter > 0 {
        let v_basis: Vec<CudaBuffer<f64>> = (0..=restart)
            .map(|_| CudaBuffer::<f64>::new(num_dofs))
            .collect();
        let z_basis: Vec<CudaBuffer<f64>> = (0..restart)
            .map(|_| CudaBuffer::<f64>::new(num_dofs))
            .collect();
        let d_w = CudaBuffer::<f64>::new(num_dofs);

        'outer: while iterations < max_iter {
            cycle += 1;
            let beta = gpu_dot(&d_r, &d_r, Some(&d_bc_mask), &d_scalar).sqrt();
            if !beta.is_finite() {
                println!("  ❌ FGMRES breakdown: residual norm が非有限値です。");
                break;
            }
            if beta / b_norm < tol {
                converged = true;
                final_relative_residual = beta / b_norm;
                break;
            }

            unsafe {
                launch_scaled_copy_masked(
                    v_basis[0].as_mut_ptr(),
                    d_r.as_ptr(),
                    d_bc_mask.as_ptr(),
                    1.0 / beta,
                    num_dofs as i32,
                    std::ptr::null_mut(),
                );
            }

            let mut h = vec![vec![0.0f64; restart]; restart + 1];
            let mut cs = vec![0.0f64; restart];
            let mut sn = vec![0.0f64; restart];
            let mut g = vec![0.0f64; restart + 1];
            g[0] = beta;

            let inner_limit = restart.min(max_iter - iterations);
            let mut used = 0usize;
            let mut inner_breakdown = false;

            for j in 0..inner_limit {
                // Flexible right preconditioning: z_j = M_j^{-1} v_j.
                // The selected preconditioner may be Block-Jacobi, Matrix-Free Chebyshev,
                // Additive Schwarz, or a two-level deflation correction.
                preconditioner.apply(
                    &v_basis[j],
                    &z_basis[j],
                    &d_bc_mask,
                    &d_nodes,
                    &d_elements,
                    num_nodes,
                    num_elements,
                    youngs_modulus,
                    poissons_ratio,
                );

                d_w.zero();
                unsafe {
                    launch_matrix_free_matvec_tet10(
                        d_nodes.as_ptr(),
                        d_elements.as_ptr(),
                        z_basis[j].as_ptr(),
                        d_w.as_mut_ptr(),
                        d_bc_mask.as_ptr(),
                        num_elements as i32,
                        youngs_modulus,
                        poissons_ratio,
                        std::ptr::null_mut(),
                    );
                }

                let w_norm_before = gpu_dot(&d_w, &d_w, Some(&d_bc_mask), &d_scalar).sqrt();
                if !w_norm_before.is_finite() {
                    println!("  ❌ FGMRES breakdown @ iter {}: ||A z_j|| が非有限値です。", iterations + 1);
                    inner_breakdown = true;
                    break;
                }

                // Modified Gram-Schmidt Arnoldi.
                for i in 0..=j {
                    let hij = gpu_dot(&d_w, &v_basis[i], Some(&d_bc_mask), &d_scalar);
                    h[i][j] = hij;
                    unsafe {
                        launch_axpy_masked(
                            d_w.as_mut_ptr(),
                            v_basis[i].as_ptr(),
                            d_bc_mask.as_ptr(),
                            -hij,
                            num_dofs as i32,
                            std::ptr::null_mut(),
                        );
                    }
                }

                // A second MGS pass is more expensive, but substantially safer for
                // the ill-conditioned elasticity problem seen in the L-angle case.
                if reorthogonalize {
                    for i in 0..=j {
                        let corr = gpu_dot(&d_w, &v_basis[i], Some(&d_bc_mask), &d_scalar);
                        h[i][j] += corr;
                        unsafe {
                            launch_axpy_masked(
                                d_w.as_mut_ptr(),
                                v_basis[i].as_ptr(),
                                d_bc_mask.as_ptr(),
                                -corr,
                                num_dofs as i32,
                                std::ptr::null_mut(),
                            );
                        }
                    }
                }

                let h_next = gpu_dot(&d_w, &d_w, Some(&d_bc_mask), &d_scalar).sqrt();
                if !h_next.is_finite() {
                    println!("  ❌ FGMRES breakdown @ iter {}: Arnoldi残差ノルムが非有限値です。", iterations + 1);
                    inner_breakdown = true;
                    break;
                }
                h[j + 1][j] = h_next;
                let happy_breakdown = h_next <= 1.0e-14 * w_norm_before.max(1.0e-300);
                if !happy_breakdown {
                    unsafe {
                        launch_scaled_copy_masked(
                            v_basis[j + 1].as_mut_ptr(),
                            d_w.as_ptr(),
                            d_bc_mask.as_ptr(),
                            1.0 / h_next,
                            num_dofs as i32,
                            std::ptr::null_mut(),
                        );
                    }
                }

                // Apply all previous Givens rotations to the new Hessenberg column.
                for i in 0..j {
                    let a = h[i][j];
                    let b = h[i + 1][j];
                    h[i][j] = cs[i] * a + sn[i] * b;
                    h[i + 1][j] = -sn[i] * a + cs[i] * b;
                }

                // New Givens rotation eliminates H[j+1,j].
                let a = h[j][j];
                let b = h[j + 1][j];
                let rho = a.hypot(b);
                if !rho.is_finite() || rho < 1.0e-300 {
                    println!("  ❌ FGMRES breakdown @ iter {}: Givens pivot がゼロ/非有限です。", iterations + 1);
                    inner_breakdown = true;
                    break;
                }
                cs[j] = a / rho;
                sn[j] = b / rho;
                h[j][j] = rho;
                h[j + 1][j] = 0.0;

                let gj = g[j];
                g[j] = cs[j] * gj;
                g[j + 1] = -sn[j] * gj;

                used = j + 1;
                iterations += 1;
                let estimated_rel = g[j + 1].abs() / b_norm;
                final_relative_residual = estimated_rel;

                if iterations % 50 == 0 || j + 1 == inner_limit || estimated_rel < tol || happy_breakdown {
                    println!(
                        "    [Iter {:5}] cycle={}, inner={:3}/{}, estimated residual={:.6e}{}",
                        iterations,
                        cycle,
                        j + 1,
                        restart,
                        estimated_rel,
                        if happy_breakdown { " (happy breakdown candidate)" } else { "" }
                    );
                }

                // Update x only at restart/end/convergence. This is standard restarted
                // FGMRES and keeps the inner Arnoldi loop entirely in the correction space.
                if estimated_rel < tol || happy_breakdown || iterations == max_iter {
                    break;
                }
            }

            if used == 0 {
                if inner_breakdown {
                    break 'outer;
                }
                break 'outer;
            }

            let y = match back_substitute_upper(&h, &g, used) {
                Some(v) => v,
                None => {
                    println!("  ❌ FGMRES breakdown: Hessenberg上三角系の後退代入に失敗しました。");
                    break 'outer;
                }
            };

            for i in 0..used {
                unsafe {
                    launch_axpy_masked(
                        d_x.as_mut_ptr(),
                        z_basis[i].as_ptr(),
                        d_bc_mask.as_ptr(),
                        y[i],
                        num_dofs as i32,
                        std::ptr::null_mut(),
                    );
                }
            }

            // Always validate the projected GMRES residual with the actual
            // matrix-free residual before accepting convergence or starting a new cycle.
            d_ax.zero();
            unsafe {
                launch_matrix_free_matvec_tet10(
                    d_nodes.as_ptr(),
                    d_elements.as_ptr(),
                    d_x.as_ptr(),
                    d_ax.as_mut_ptr(),
                    d_bc_mask.as_ptr(),
                    num_elements as i32,
                    youngs_modulus,
                    poissons_ratio,
                    std::ptr::null_mut(),
                );
                launch_compute_initial_residual(
                    d_r.as_mut_ptr(),
                    d_b.as_ptr(),
                    d_ax.as_ptr(),
                    d_bc_mask.as_ptr(),
                    num_dofs as i32,
                    std::ptr::null_mut(),
                );
            }
            let true_norm = gpu_dot(&d_r, &d_r, Some(&d_bc_mask), &d_scalar).sqrt();
            let true_rel = true_norm / b_norm;
            let estimated_rel = g[used].abs() / b_norm;
            let drift = (estimated_rel - true_rel).abs() / true_rel.max(1.0e-300);
            final_relative_residual = true_rel;

            println!(
                "      ↳ restart/update: true={:.6e}, projected={:.6e}, drift={:.3e}",
                true_rel, estimated_rel, drift
            );

            if true_rel < tol {
                converged = true;
                println!(
                    "  ✅ GPU FGMRES({}) が {} 回 ({} cycles) で true residual を満たして収束しました！",
                    restart, iterations, cycle
                );
                break 'outer;
            }

            if inner_breakdown {
                break 'outer;
            }
        }
    }

    if !converged {
        println!(
            "  ⚠️ FGMRES({})は max_iterations={} 以内に目標残差 {:.3e} を達成しませんでした。最終 true 相対残差={:.6e}",
            restart, max_iter, tol, final_relative_residual
        );
    }

    let stats = SolveStats {
        iterations,
        converged,
        final_relative_residual,
        initial_residual_norm,
        rhs_norm: b_norm,
        chebyshev_lambda_min,
        chebyshev_lambda_max,
    };
    (d_x.to_vec(), stats)
}

pub fn compute_reaction_forces(
    nodes: &[f64],
    elements: &[i32],
    u: &[f64],
    rhs_dofs: &[i32],
    rhs_values: &[f64],
    num_nodes: usize,
    num_elements: usize,
    youngs_modulus: f64,
    poissons_ratio: f64,
) -> Vec<f64> {
    let num_dofs = num_nodes * 3;
    let mut h_b = vec![0.0f64; num_dofs];
    for i in 0..rhs_dofs.len() {
        h_b[rhs_dofs[i] as usize] += rhs_values[i];
    }

    let d_nodes = CudaBuffer::from_slice(nodes);
    let d_elements = CudaBuffer::from_slice(elements);
    let d_u = CudaBuffer::from_slice(u);
    let d_au = CudaBuffer::<f64>::new(num_dofs);
    let d_zero_mask = CudaBuffer::<i32>::new(num_dofs);

    unsafe {
        launch_matrix_free_matvec_tet10(
            d_nodes.as_ptr(),
            d_elements.as_ptr(),
            d_u.as_ptr(),
            d_au.as_mut_ptr(),
            d_zero_mask.as_ptr(),
            num_elements as i32,
            youngs_modulus,
            poissons_ratio,
            std::ptr::null_mut(),
        );
    }

    let h_au = d_au.to_vec();
    let mut reaction = vec![0.0f64; num_dofs];
    for i in 0..num_dofs {
        reaction[i] = h_au[i] - h_b[i];
    }
    reaction
}
