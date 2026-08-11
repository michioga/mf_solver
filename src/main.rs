// src/main.rs
mod config;
mod cuda;
mod fem;

use clap::Parser;
use std::collections::HashMap;
use std::time::Instant;

use config::Config;
use fem::element::validate_tet10_jacobians;
use fem::matrix_free_solver::{
    compute_reaction_forces, solve_matrix_free_fgmres, solve_matrix_free_pcg,
};
use fem::msh_parser::load_msh;
use fem::rcm::{apply_rcm, compute_bandwidth};
use fem::stress::compute_von_mises_stress;
use fem::vtk_export::export_vtu_advanced;

/// Matrix-Free GPU Krylov FEM Solver (PCG / FGMRES, Tet10)
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// 全体制御ファイルのパス (FrontISTRスタイル)
    #[arg(short, long, default_value = "mf_solver.toml")]
    config: String,
}

fn main() {
    let args = Args::parse();

    // 1. 制御ファイルの読み込み
    let config = match Config::load(&args.config) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("❌ 設定エラー: {}", e);
            return;
        }
    };

    let solver_type = config.solver.r#type.trim().to_ascii_lowercase();
    let solver_kind = match solver_type.as_str() {
        "pcg" | "cg" => "pcg",
        "fgmres" | "gmres" => "fgmres",
        other => {
            eprintln!("❌ 未対応の solver.type='{}' です。'pcg' または 'fgmres' を指定してください。", other);
            return;
        }
    };
    if solver_kind == "fgmres" && config.solver.fgmres_restart < 2 {
        eprintln!("❌ solver.fgmres_restart は 2 以上を指定してください。");
        return;
    }

    let preconditioner_kind = config.solver.preconditioner.trim().to_ascii_lowercase();
    match preconditioner_kind.as_str() {
        "block_jacobi" | "block-jacobi" | "bj" |
        "chebyshev" | "cheb" | "matrix_free_chebyshev" | "matrix-free-chebyshev" |
        "schwarz" | "additive_schwarz" | "additive-schwarz" | "as" |
        "deflation" | "two_level" | "two-level" => {}
        other => {
            eprintln!("❌ 未対応の solver.preconditioner='{}' です。block_jacobi / chebyshev / schwarz / deflation を指定してください。", other);
            return;
        }
    }

    let deflation_selected = matches!(
        preconditioner_kind.as_str(),
        "deflation" | "two_level" | "two-level"
    );
    let deflation_base_kind = config.solver.deflation_base.trim().to_ascii_lowercase();

    if config.solver.schwarz_core_nodes == 0 {
        eprintln!("❌ solver.schwarz_core_nodes は 1 以上を指定してください。");
        return;
    }
    if config.solver.schwarz_diagonal_shift < 0.0 {
        eprintln!("❌ solver.schwarz_diagonal_shift は 0 以上を指定してください。");
        return;
    }
    if deflation_selected {
        match deflation_base_kind.as_str() {
            "block_jacobi" | "block-jacobi" | "bj" |
            "chebyshev" | "cheb" | "matrix_free_chebyshev" | "matrix-free-chebyshev" |
            "schwarz" | "additive_schwarz" | "additive-schwarz" | "as" => {}
            other => {
                eprintln!("❌ solver.deflation_base='{}' は未対応です。block_jacobi / chebyshev / schwarz を指定してください。", other);
                return;
            }
        }
        match config.solver.deflation_basis.trim().to_ascii_lowercase().as_str() {
            "rigid" | "rigid_body" | "rigid-body" | "linear" | "polynomial" => {}
            other => {
                eprintln!("❌ solver.deflation_basis='{}' は未対応です。rigid / linear を指定してください。", other);
                return;
            }
        }
    }

    let direct_chebyshev = matches!(
        preconditioner_kind.as_str(),
        "chebyshev" | "cheb" | "matrix_free_chebyshev" | "matrix-free-chebyshev"
    );
    let deflation_chebyshev = deflation_selected && matches!(
        deflation_base_kind.as_str(),
        "chebyshev" | "cheb" | "matrix_free_chebyshev" | "matrix-free-chebyshev"
    );
    let uses_chebyshev = direct_chebyshev || deflation_chebyshev;
    if uses_chebyshev {
        if config.solver.chebyshev_degree == 0 {
            eprintln!("❌ solver.chebyshev_degree は 1 以上を指定してください。");
            return;
        }
        if !(config.solver.chebyshev_lambda_min_ratio > 0.0
            && config.solver.chebyshev_lambda_min_ratio < 1.0)
        {
            eprintln!("❌ solver.chebyshev_lambda_min_ratio は 0 < ratio < 1 としてください。");
            return;
        }
        if config.solver.chebyshev_lambda_max <= 0.0
            && config.solver.chebyshev_power_iterations < 2
        {
            eprintln!("❌ 自動lambda_max推定では solver.chebyshev_power_iterations は 2 以上が必要です。");
            return;
        }
        if config.solver.chebyshev_lambda_max_safety < 1.0 {
            eprintln!("❌ solver.chebyshev_lambda_max_safety は 1.0 以上を指定してください。");
            return;
        }
        if config.solver.chebyshev_lambda_min > 0.0
            && config.solver.chebyshev_lambda_max > 0.0
            && config.solver.chebyshev_lambda_min >= config.solver.chebyshev_lambda_max
        {
            eprintln!("❌ Chebyshevの手動スペクトル範囲は lambda_min < lambda_max としてください。");
            return;
        }
    }

    let direct_schwarz = matches!(
        preconditioner_kind.as_str(),
        "schwarz" | "additive_schwarz" | "additive-schwarz" | "as"
    );
    let deflation_schwarz = deflation_selected && matches!(
        deflation_base_kind.as_str(),
        "schwarz" | "additive_schwarz" | "additive-schwarz" | "as"
    );
    let uses_schwarz = direct_schwarz || deflation_schwarz;

    println!("======================================================================");
    println!("  🚀 mf_solver: Matrix-Free GPU Krylov Solver (Tet10)");
    println!("  🔎 verification-report: v9 (Matrix-Free Chebyshev + v8 Tet10 fixes)");
    println!("======================================================================");
    println!("  - 制御ファイル   : {}", args.config);
    println!("  - 入力メッシュ   : {}", config.input.mesh_file);
    println!("  - 出力VTKファイル: {}", config.output.vtu_file);
    println!("  - 検証レポート   : {}", config.output.validation_report_file);
    println!(
        "  - ヤング率       : {:.2e} Pa",
        config.material.youngs_modulus
    );
    println!("  - ポアソン比     : {:.2}", config.material.poissons_ratio);
    println!("  - Krylov solver  : {}", if solver_kind == "pcg" { "PCG" } else { "FGMRES" });
    println!("  - 前処理          : {}", config.solver.preconditioner);
    if uses_schwarz {
        println!("  - Schwarz core    : {} nodes", config.solver.schwarz_core_nodes);
        println!("  - Schwarz overlap : {} nodes", config.solver.schwarz_overlap_nodes);
    }
    if uses_chebyshev {
        println!("  - Chebyshev degree: {}", config.solver.chebyshev_degree);
        if config.solver.chebyshev_lambda_max > 0.0 {
            println!("  - Cheb lambda max : {:.6e} (manual)", config.solver.chebyshev_lambda_max);
        } else {
            println!(
                "  - Cheb lambda max : auto power={} safety={:.3}",
                config.solver.chebyshev_power_iterations,
                config.solver.chebyshev_lambda_max_safety
            );
        }
        if config.solver.chebyshev_lambda_min > 0.0 {
            println!("  - Cheb lambda min : {:.6e} (manual)", config.solver.chebyshev_lambda_min);
        } else {
            println!("  - Cheb min ratio  : {:.3}", config.solver.chebyshev_lambda_min_ratio);
        }
    }
    if deflation_selected {
        println!("  - Deflation base  : {}", config.solver.deflation_base);
        println!("  - Deflation basis : {}", config.solver.deflation_basis);
    }
    if solver_kind == "fgmres" {
        println!("  - FGMRES restart : {}", config.solver.fgmres_restart);
        println!("  - FGMRES reorth  : {}", config.solver.fgmres_reorthogonalize);
    }
    println!("  - 目標相対残差   : {:.1e}", config.solver.tolerance);
    println!("======================================================================\n");

    // 2. メッシュの読み込み
    println!(
        "[1/5] Gmsh メッシュファイル ({}) を読み込み中...",
        config.input.mesh_file
    );
    let mut mesh_data = match load_msh(&config.input.mesh_file) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("❌ メッシュ読み込みエラー: {}", e);
            return;
        }
    };

    // mm -> m 単位変換
    for coord in &mut mesh_data.nodes_flat {
        *coord *= 0.001;
    }

    let num_nodes = mesh_data.num_nodes;
    let num_elements = mesh_data.num_elements;
    let num_dofs = num_nodes * 3;
    let nodes_per_elem = mesh_data.nodes_per_element;

    // internal node index -> original Gmsh node tag.
    // RCM後の極値節点を元メッシュ上で特定するため保持する。
    let mut internal_to_gmsh_tag = vec![0usize; num_nodes];
    for (&tag, &idx) in &mesh_data.tag_to_index {
        if idx < num_nodes {
            internal_to_gmsh_tag[idx] = tag;
        }
    }

    if nodes_per_elem != 10 {
        eprintln!(
            "❌ エラー: 本ソルバーは Tet10 (2次テトラ要素: 10節点) 専用です。(入力: {} 節点/要素)",
            nodes_per_elem
        );
        return;
    }

    println!("  - 要素数       : {}", num_elements);
    println!("  - 節点数       : {}", num_nodes);
    println!(
        "  - 総自由度数   : {} (約 {:.2} 万DOF)",
        num_dofs,
        num_dofs as f64 / 10000.0
    );

    // 3. RCM オーダリング適用 (すべての Physical Group 節点リストを一度に再マッピング)
    println!("\n[2/5] GPUキャッシュ最適化のための RCM オーダリングを実行中...");
    let bw_before = compute_bandwidth(&mesh_data.elements_flat, nodes_per_elem);

    // ダミーのリストを作成して apply_rcm を利用
    let empty_vec = Vec::new();
    let (rcm_nodes, rcm_elements, _, _, old_to_new, new_to_old) = apply_rcm(
        &mesh_data.nodes_flat,
        &mesh_data.elements_flat,
        &empty_vec,
        &empty_vec,
        num_nodes,
        nodes_per_elem,
    );

    // Physical Groups の節点インデックスを RCM 新インデックスへ変換
    let mut rcm_physical_groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (name, nodes) in &mesh_data.physical_groups {
        let new_nodes: Vec<usize> = nodes.iter().map(|&old_id| old_to_new[old_id]).collect();
        rcm_physical_groups.insert(name.clone(), new_nodes);
    }

    let bw_after = compute_bandwidth(&rcm_elements, nodes_per_elem);
    println!(
        "  - バンド幅: {} -> {} (↓ {:.1}%)",
        bw_before,
        bw_after,
        (bw_before - bw_after) as f64 / bw_before as f64 * 100.0
    );

    // Tet10 geometry/Jacobian validation.  A consistently negative orientation is
    // allowed; sign changes inside one curved element are not.
    let jacobian_diag = match validate_tet10_jacobians(&rcm_nodes, &rcm_elements, num_elements) {
        Ok(j) => {
            println!(
                "  - Tet10 Jacobian検証: positive={} / negative-orientation={}, |detJ| range [{:.3e}, {:.3e}]",
                j.positive_orientation_elements,
                j.negative_orientation_elements,
                j.min_abs_det_j,
                j.max_abs_det_j
            );
            if j.negative_orientation_elements > 0 {
                println!(
                    "    ℹ️ negative-orientation要素は符号付きJ^(-1) + |detJ|積分で処理します。"
                );
            }
            j
        }
        Err(e) => {
            eprintln!("❌ Tet10 Jacobian検証失敗: {}", e);
            return;
        }
    };

    // 4. 動的境界条件の構築
    println!("\n[3/5] 境界条件の適用 (TOML 設定とのマッピング)...");
    let mut bc_dofs = Vec::new();
    let mut bc_values = vec![0.0f64; num_dofs];

    for fix in &config.boundary_conditions.fix {
        if let Some(nodes) = rcm_physical_groups.get(&fix.name) {
            // value は、(1) 3要素 [ux,uy,uz]、(2) dofs と同じ長さ、
            // (3) 空 (= 0) のいずれかを受け付ける。
            let values_mode = if fix.value.is_empty() {
                0
            } else if fix.value.len() == 3 {
                1
            } else if fix.value.len() == fix.dofs.len() {
                2
            } else {
                eprintln!(
                    "❌ FixCondition '{}' の value は空、3要素、または dofs と同じ長さで指定してください。",
                    fix.name
                );
                return;
            };

            for &node in nodes {
                for (local_i, dof) in fix.dofs.iter().enumerate() {
                    let (component, label) = match dof.to_lowercase().as_str() {
                        "x" => (0usize, "x"),
                        "y" => (1usize, "y"),
                        "z" => (2usize, "z"),
                        _ => {
                            eprintln!("❌ FixCondition '{}' に未知のDOF '{}' があります。", fix.name, dof);
                            return;
                        }
                    };
                    let value = match values_mode {
                        0 => 0.0,
                        1 => fix.value[component],
                        2 => fix.value[local_i],
                        _ => unreachable!(),
                    };
                    let gdof = node * 3 + component;
                    if !bc_dofs.contains(&(gdof as i32)) {
                        bc_dofs.push(gdof as i32);
                    }
                    bc_values[gdof] = value;
                    let _ = label;
                }
            }
        } else {
            println!(
                "  ⚠️ 警告: Physical Group '{}' がメッシュ内に見つかりません。",
                fix.name
            );
        }
    }

    let mut rhs_dofs = Vec::new();
    let mut rhs_values = Vec::new();
    let mut total_applied_force = [0.0f64; 3];

    for load in &config.boundary_conditions.load {
        if let Some(nodes) = rcm_physical_groups.get(&load.name) {
            if let Some(f) = &load.force {
                if f.len() == 3 {
                    if load.r#type != "total_force" {
                        eprintln!(
                            "❌ 現在サポートする荷重 type は 'total_force' のみです: '{}'",
                            load.r#type
                        );
                        return;
                    }
                    println!(
                        "  - [荷重適用] Group '{}': {} 節点, 総荷重=[{:+.6e}, {:+.6e}, {:+.6e}] N",
                        load.name, nodes.len(), f[0], f[1], f[2]
                    );
                    let weight = 1.0 / nodes.len() as f64;
                    println!(
                        "      均等節点荷重         : [{:+.6e}, {:+.6e}, {:+.6e}] N/node",
                        f[0] * weight, f[1] * weight, f[2] * weight
                    );
                    for &node in nodes {
                        if f[0] != 0.0 { rhs_dofs.push((node*3) as i32); rhs_values.push(f[0]*weight); }
                        if f[1] != 0.0 { rhs_dofs.push((node*3+1) as i32); rhs_values.push(f[1]*weight); }
                        if f[2] != 0.0 { rhs_dofs.push((node*3+2) as i32); rhs_values.push(f[2]*weight); }
                    }
                    total_applied_force[0] += f[0];
                    total_applied_force[1] += f[1];
                    total_applied_force[2] += f[2];
                } else {
                    eprintln!("❌ LoadCondition '{}' の force は3要素で指定してください。", load.name);
                    return;
                }
            }
        } else {
            println!(
                "  ⚠️ 警告: Physical Group '{}' がメッシュ内に見つかりません。",
                load.name
            );
        }
    }

    // 境界条件・荷重の入力検証
    let mut bc_value_min = f64::INFINITY;
    let mut bc_value_max = f64::NEG_INFINITY;
    let mut prescribed_count = 0usize;
    for &dof in &bc_dofs {
        let v = bc_values[dof as usize];
        bc_value_min = bc_value_min.min(v);
        bc_value_max = bc_value_max.max(v);
        if v.abs() > 0.0 {
            prescribed_count += 1;
        }
    }

    let mut rhs_check = vec![0.0f64; num_dofs];
    for i in 0..rhs_dofs.len() {
        rhs_check[rhs_dofs[i] as usize] += rhs_values[i];
    }
    let mut nodal_force_sum = [0.0f64; 3];
    for node in 0..num_nodes {
        nodal_force_sum[0] += rhs_check[node * 3];
        nodal_force_sum[1] += rhs_check[node * 3 + 1];
        nodal_force_sum[2] += rhs_check[node * 3 + 2];
    }

    println!("\n  【入力検証】");
    println!("    Dirichlet拘束DOF数       : {} / {}", bc_dofs.len(), num_dofs);
    println!("    非ゼロ指定変位DOF数      : {}", prescribed_count);
    if bc_dofs.is_empty() {
        println!("    ⚠️ Dirichlet拘束DOFがありません。剛体モードのため静解析は特異になります。");
    } else if prescribed_count > 0 {
        println!("    指定変位の範囲           : [{:+.6e}, {:+.6e}] m", bc_value_min, bc_value_max);
    } else {
        println!("    指定変位                 : 全拘束DOFで 0 m");
    }
    println!(
        "    入力荷重ベクトル        : [{:+.6e}, {:+.6e}, {:+.6e}] N",
        total_applied_force[0], total_applied_force[1], total_applied_force[2]
    );
    println!(
        "    節点荷重の実合計         : [{:+.6e}, {:+.6e}, {:+.6e}] N",
        nodal_force_sum[0], nodal_force_sum[1], nodal_force_sum[2]
    );
    let load_sum_err = [
        nodal_force_sum[0] - total_applied_force[0],
        nodal_force_sum[1] - total_applied_force[1],
        nodal_force_sum[2] - total_applied_force[2],
    ];
    println!(
        "    荷重配分誤差             : [{:+.6e}, {:+.6e}, {:+.6e}] N",
        load_sum_err[0], load_sum_err[1], load_sum_err[2]
    );

    // 5. 解析実行
    let solver_display = if solver_kind == "pcg" { "PCG".to_string() } else { format!("FGMRES({})", config.solver.fgmres_restart) };
    println!("\n[4/5] Matrix-Free GPU {} 求解実行中 (preconditioner={})...", solver_display, config.solver.preconditioner);
    let start_solve = Instant::now();

    let (u, solve_stats) = if solver_kind == "pcg" {
        solve_matrix_free_pcg(
            &rcm_nodes,
            &rcm_elements,
            &bc_dofs,
            &bc_values,
            &rhs_dofs,
            &rhs_values,
            num_nodes,
            num_elements,
            config.material.youngs_modulus,
            config.material.poissons_ratio,
            &config.solver,
        )
    } else {
        solve_matrix_free_fgmres(
            &rcm_nodes,
            &rcm_elements,
            &bc_dofs,
            &bc_values,
            &rhs_dofs,
            &rhs_values,
            num_nodes,
            num_elements,
            config.material.youngs_modulus,
            config.material.poissons_ratio,
            &config.solver,
        )
    };

    let solve_time = start_solve.elapsed().as_secs_f64();
    println!("  - Matrix-Free GPU 求解時間: {:.3} 秒", solve_time);
    println!("  - {}反復回数             : {}", solver_display, solve_stats.iterations);
    println!("  - {}最終相対残差         : {:.12e}", solver_display, solve_stats.final_relative_residual);

    // 6. ポスプロ計算
    println!("\n[5/5] ポスプロ解析計算を実行中 (反力・Von Mises 応力)...");

    let reactions = compute_reaction_forces(
        &rcm_nodes,
        &rcm_elements,
        &u,
        &rhs_dofs,
        &rhs_values,
        num_nodes,
        num_elements,
        config.material.youngs_modulus,
        config.material.poissons_ratio,
    );

    let mut rx_sum = 0.0f64;
    let mut ry_sum = 0.0f64;
    let mut rz_sum = 0.0f64;
    let mut free_residual_sq = 0.0f64;
    let mut free_load_sq = 0.0f64;
    let mut ku_dot_u = 0.0f64;
    let mut max_u_norm = 0.0f64;
    let mut max_ux = 0.0f64;
    let mut max_uy = 0.0f64;
    let mut max_uz = 0.0f64;
    let mut min_ux = f64::INFINITY;
    let mut min_uy = f64::INFINITY;
    let mut min_uz = f64::INFINITY;
    let mut max_ux_val = f64::NEG_INFINITY;
    let mut max_uy_val = f64::NEG_INFINITY;
    let mut max_uz_val = f64::NEG_INFINITY;
    let bc_set: std::collections::HashSet<usize> = bc_dofs.iter().map(|&d| d as usize).collect();

    // 反力は拘束DOFだけを合計。自由DOFでは Ku-f が残差になるため、別途数値平衡を検証する。
    for dof in 0..num_dofs {
        let ku_minus_f = reactions[dof];
        let f = rhs_check[dof];
        let u_i = u[dof];
        ku_dot_u += u_i * (ku_minus_f + f);
        if bc_set.contains(&dof) {
            match dof % 3 {
                0 => rx_sum += ku_minus_f,
                1 => ry_sum += ku_minus_f,
                2 => rz_sum += ku_minus_f,
                _ => unreachable!(),
            }
        } else {
            free_residual_sq += ku_minus_f * ku_minus_f;
            free_load_sq += f * f;
        }
    }

    for chunk in u.chunks_exact(3) {
        let ux = chunk[0];
        let uy = chunk[1];
        let uz = chunk[2];
        let un = (ux * ux + uy * uy + uz * uz).sqrt();
        max_u_norm = max_u_norm.max(un);
        max_ux = max_ux.max(ux.abs());
        max_uy = max_uy.max(uy.abs());
        max_uz = max_uz.max(uz.abs());
        min_ux = min_ux.min(ux);
        min_uy = min_uy.min(uy);
        min_uz = min_uz.min(uz);
        max_ux_val = max_ux_val.max(ux);
        max_uy_val = max_uy_val.max(uy);
        max_uz_val = max_uz_val.max(uz);
    }

    let free_residual_norm = free_residual_sq.sqrt();
    let free_load_norm = free_load_sq.sqrt();
    let free_residual_scale = free_load_norm.max(solve_stats.rhs_norm).max(1.0e-30);
    let free_residual_rel = free_residual_norm / free_residual_scale;
    let equilibrium = [
        total_applied_force[0] + rx_sum,
        total_applied_force[1] + ry_sum,
        total_applied_force[2] + rz_sum,
    ];
    let equilibrium_norm = (equilibrium[0] * equilibrium[0]
        + equilibrium[1] * equilibrium[1]
        + equilibrium[2] * equilibrium[2])
        .sqrt();
    let external_force_norm = (total_applied_force[0] * total_applied_force[0]
        + total_applied_force[1] * total_applied_force[1]
        + total_applied_force[2] * total_applied_force[2])
        .sqrt();
    let reaction_force_norm = (rx_sum * rx_sum + ry_sum * ry_sum + rz_sum * rz_sum).sqrt();
    let force_scale = external_force_norm.max(reaction_force_norm).max(1.0e-30);
    let equilibrium_rel = equilibrium_norm / force_scale;

    // 力の釣合いに加えて、原点まわりのモーメント釣合いも検証する。
    // M = r x F。座標はメッシュ読み込み後に m へ変換済み。
    let mut applied_moment = [0.0f64; 3];
    let mut reaction_moment = [0.0f64; 3];
    for node in 0..num_nodes {
        let x = rcm_nodes[node * 3];
        let y = rcm_nodes[node * 3 + 1];
        let z = rcm_nodes[node * 3 + 2];
        let fx = rhs_check[node * 3];
        let fy = rhs_check[node * 3 + 1];
        let fz = rhs_check[node * 3 + 2];
        applied_moment[0] += y * fz - z * fy;
        applied_moment[1] += z * fx - x * fz;
        applied_moment[2] += x * fy - y * fx;

        let rx = if bc_set.contains(&(node * 3)) { reactions[node * 3] } else { 0.0 };
        let ry = if bc_set.contains(&(node * 3 + 1)) { reactions[node * 3 + 1] } else { 0.0 };
        let rz = if bc_set.contains(&(node * 3 + 2)) { reactions[node * 3 + 2] } else { 0.0 };
        reaction_moment[0] += y * rz - z * ry;
        reaction_moment[1] += z * rx - x * rz;
        reaction_moment[2] += x * ry - y * rx;
    }
    let moment_equilibrium = [
        applied_moment[0] + reaction_moment[0],
        applied_moment[1] + reaction_moment[1],
        applied_moment[2] + reaction_moment[2],
    ];
    let moment_equilibrium_norm = (moment_equilibrium[0] * moment_equilibrium[0]
        + moment_equilibrium[1] * moment_equilibrium[1]
        + moment_equilibrium[2] * moment_equilibrium[2])
        .sqrt();
    let applied_moment_norm = (applied_moment[0] * applied_moment[0]
        + applied_moment[1] * applied_moment[1]
        + applied_moment[2] * applied_moment[2])
        .sqrt();
    let reaction_moment_norm = (reaction_moment[0] * reaction_moment[0]
        + reaction_moment[1] * reaction_moment[1]
        + reaction_moment[2] * reaction_moment[2])
        .sqrt();
    let moment_scale = applied_moment_norm.max(reaction_moment_norm).max(1.0e-30);
    let moment_equilibrium_rel = moment_equilibrium_norm / moment_scale;

    // エネルギー検証:
    //   U = 1/2 u^T K u
    //   u^T K u = u^T(f + R)
    // したがって、反力を含む全外力仕事 W_total は 2U と一致する。
    let internal_work = ku_dot_u;
    let strain_energy = 0.5 * internal_work;
    let mut applied_work = 0.0f64;
    let mut reaction_work = 0.0f64;
    for dof in 0..num_dofs {
        applied_work += rhs_check[dof] * u[dof];
        if bc_set.contains(&dof) {
            reaction_work += reactions[dof] * u[dof];
        }
    }
    let total_external_work = applied_work + reaction_work;
    let energy_balance = 2.0 * strain_energy - total_external_work;
    let energy_scale = internal_work.abs().max(total_external_work.abs()).max(1.0e-30);
    let energy_balance_rel = energy_balance.abs() / energy_scale;

    let von_mises = compute_von_mises_stress(
        &rcm_nodes,
        &rcm_elements,
        &u,
        num_elements,
        config.material.youngs_modulus,
        config.material.poissons_ratio,
    );

    let max_vm = von_mises.iter().cloned().fold(0.0, f64::max);

    // ---------------------------------------------------------------
    // 数値検証レポート
    // ---------------------------------------------------------------
    // 判定閾値は選択したKrylov solverの toleranceを基準にする。
    // ただし荷重の単純な合計誤差については丸め誤差レベルを別途表示する。
    let verification_tol = config.solver.tolerance;
    let load_sum_norm = (load_sum_err[0] * load_sum_err[0]
        + load_sum_err[1] * load_sum_err[1]
        + load_sum_err[2] * load_sum_err[2])
        .sqrt();
    let load_sum_rel = load_sum_norm / external_force_norm.max(1.0e-30);
    let force_pass = equilibrium_rel.is_finite() && equilibrium_rel <= verification_tol;
    let moment_pass = moment_equilibrium_rel.is_finite() && moment_equilibrium_rel <= verification_tol;
    let residual_pass = free_residual_rel.is_finite() && free_residual_rel <= verification_tol * 1.25;
    let energy_pass = energy_balance_rel.is_finite() && energy_balance_rel <= verification_tol * 10.0;
    let load_pass = load_sum_rel.is_finite() && load_sum_rel <= 1.0e-12;
    let finite_pass = u.iter().all(|v| v.is_finite())
        && reactions.iter().all(|v| v.is_finite())
        && von_mises.iter().all(|v| v.is_finite())
        && internal_work.is_finite()
        && strain_energy.is_finite();
    let energy_positive_pass = strain_energy >= -1.0e-12 * internal_work.abs().max(1.0e-30);

    // 最大変位の節点を記録（RCM後のnode番号）。
    let mut max_u_node = 0usize;
    let mut max_uy_node = 0usize;
    let mut max_u_value = -1.0f64;
    let mut max_uy_value = -1.0f64;
    for node in 0..num_nodes {
        let ux = u[node * 3];
        let uy = u[node * 3 + 1];
        let uz = u[node * 3 + 2];
        let un = (ux * ux + uy * uy + uz * uz).sqrt();
        if un > max_u_value {
            max_u_value = un;
            max_u_node = node;
        }
        if uy.abs() > max_uy_value {
            max_uy_value = uy.abs();
            max_uy_node = node;
        }
    }

    println!("\n======================================================================");
    println!("  【数値検証レポート v6】");
    println!("======================================================================");
    println!("  【1. Krylov solver収束性 ({})】", solver_display);
    println!("    初期残差ノルム ||r0||   : {:.12e}", solve_stats.initial_residual_norm);
    println!("    有効RHSノルム ||b_eff||  : {:.12e}", solve_stats.rhs_norm);
    println!("    反復回数                  : {}", solve_stats.iterations);
    println!("    最終相対残差              : {:.12e}", solve_stats.final_relative_residual);
    println!("    目標相対残差              : {:.12e}", verification_tol);
    println!("    判定                      : {}", if solve_stats.converged { "PASS" } else { "FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【2. 荷重入力の整合性】");
    println!("    入力総荷重 [N]            : [{:+.12e}, {:+.12e}, {:+.12e}]",
        total_applied_force[0], total_applied_force[1], total_applied_force[2]);
    println!("    節点荷重合計 [N]          : [{:+.12e}, {:+.12e}, {:+.12e}]",
        nodal_force_sum[0], nodal_force_sum[1], nodal_force_sum[2]);
    println!("    荷重合計誤差 [N]          : [{:+.12e}, {:+.12e}, {:+.12e}]",
        load_sum_err[0], load_sum_err[1], load_sum_err[2]);
    println!("    荷重合計相対誤差          : {:.12e}", load_sum_rel);
    println!("    判定                      : {}", if load_pass { "PASS" } else { "FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【3. 力の平衡】");
    println!("    外力合計 [N]              : [{:+.12e}, {:+.12e}, {:+.12e}]",
        total_applied_force[0], total_applied_force[1], total_applied_force[2]);
    println!("    固定端反力合計 [N]        : [{:+.12e}, {:+.12e}, {:+.12e}]",
        rx_sum, ry_sum, rz_sum);
    println!("    残差力 F+R [N]            : [{:+.12e}, {:+.12e}, {:+.12e}]",
        equilibrium[0], equilibrium[1], equilibrium[2]);
    println!("    ||F+R|| [N]               : {:.12e}", equilibrium_norm);
    println!("    相対平衡誤差              : {:.12e}", equilibrium_rel);
    println!("    判定                      : {}", if force_pass { "PASS" } else { "WARN/FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【4. モーメント平衡（原点まわり）】");
    println!("    外力モーメント [N m]      : [{:+.12e}, {:+.12e}, {:+.12e}]",
        applied_moment[0], applied_moment[1], applied_moment[2]);
    println!("    反力モーメント [N m]      : [{:+.12e}, {:+.12e}, {:+.12e}]",
        reaction_moment[0], reaction_moment[1], reaction_moment[2]);
    println!("    残差モーメント [N m]      : [{:+.12e}, {:+.12e}, {:+.12e}]",
        moment_equilibrium[0], moment_equilibrium[1], moment_equilibrium[2]);
    println!("    ||M_ext+M_reac|| [N m]    : {:.12e}", moment_equilibrium_norm);
    println!("    相対モーメント誤差        : {:.12e}", moment_equilibrium_rel);
    println!("    判定                      : {}", if moment_pass { "PASS" } else { "WARN/FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【5. 自由DOF方程式残差】");
    println!("    ||Ku-f||_free [N]         : {:.12e}", free_residual_norm);
    println!("    ||f||_free [N]            : {:.12e}", free_load_norm);
    println!("    相対自由DOF残差          : {:.12e}", free_residual_rel);
    println!("    判定                      : {}", if residual_pass { "PASS" } else { "WARN/FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【6. エネルギー整合性】");
    println!("    uᵀKu [J]                  : {:.12e}", internal_work);
    println!("    ひずみエネルギー U=1/2uᵀKu [J] : {:.12e}", strain_energy);
    println!("    荷重仕事 fᵀu [J]          : {:.12e}", applied_work);
    println!("    反力仕事 Rᵀu [J]         : {:.12e}", reaction_work);
    println!("    全外力仕事 (f+R)ᵀu [J]   : {:.12e}", total_external_work);
    println!("    エネルギー残差 2U-W [J]   : {:.12e}", energy_balance);
    println!("    相対エネルギー誤差       : {:.12e}", energy_balance_rel);
    println!("    判定                      : {}", if energy_pass { "PASS" } else { "WARN/FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【7. 変位】");
    println!("    |Ux|max                   : {:.12e} m ({:.6e} mm)", max_ux, max_ux * 1000.0);
    println!("    |Uy|max                   : {:.12e} m ({:.6e} mm)", max_uy, max_uy * 1000.0);
    println!("    |Uz|max                   : {:.12e} m ({:.6e} mm)", max_uz, max_uz * 1000.0);
    println!("    |U|max                    : {:.12e} m ({:.6e} mm)", max_u_norm, max_u_norm * 1000.0);
    println!("    |U|max node (RCM)         : {}", max_u_node);
    println!("    |U|max node (Gmsh tag)    : {}", internal_to_gmsh_tag[new_to_old[max_u_node]]);
    println!("    |Uy|max node (RCM)        : {}", max_uy_node);
    println!("    |Uy|max node (Gmsh tag)   : {}", internal_to_gmsh_tag[new_to_old[max_uy_node]]);
    println!("    Ux range                 : [{:+.6e}, {:+.6e}] m", min_ux, max_ux_val);
    println!("    Uy range                 : [{:+.6e}, {:+.6e}] m", min_uy, max_uy_val);
    println!("    Uz range                 : [{:+.6e}, {:+.6e}] m", min_uz, max_uz_val);
    println!("  --------------------------------------------------------------------");

    println!("  【8. 応力】");
    println!("    最大 Von Mises 応力       : {:.12e} Pa ({:.6e} MPa)", max_vm, max_vm / 1.0e6);
    println!("  --------------------------------------------------------------------");

    println!("  【9. 数値健全性】");
    println!("    NaN/Inf                   : {}", if finite_pass { "なし (PASS)" } else { "検出 (FAIL)" });
    println!("    ひずみエネルギー非負性   : {}", if energy_positive_pass { "PASS" } else { "FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【10. 全体検証】");
    let overall_pass = solve_stats.converged
        && load_pass
        && force_pass
        && moment_pass
        && residual_pass
        && energy_pass
        && finite_pass
        && energy_positive_pass;
    println!("    Solver convergence       : {}", if solve_stats.converged { "PASS" } else { "FAIL" });
    println!("    Load consistency         : {}", if load_pass { "PASS" } else { "FAIL" });
    println!("    Force equilibrium        : {}", if force_pass { "PASS" } else { "WARN/FAIL" });
    println!("    Moment equilibrium       : {}", if moment_pass { "PASS" } else { "WARN/FAIL" });
    println!("    Free-DOF residual        : {}", if residual_pass { "PASS" } else { "WARN/FAIL" });
    println!("    Energy consistency       : {}", if energy_pass { "PASS" } else { "WARN/FAIL" });
    println!("    Finite values            : {}", if finite_pass { "PASS" } else { "FAIL" });
    println!("    Non-negative strain U    : {}", if energy_positive_pass { "PASS" } else { "FAIL" });
    println!("    総合判定                 : {}", if overall_pass { "PASS" } else { "WARN/FAIL" });
    println!("  --------------------------------------------------------------------");

    println!("  【11. 性能】");
    println!("    Krylov solver            : {}", solver_display);
    println!("    Preconditioner           : {}", config.solver.preconditioner);
    if uses_chebyshev {
        println!("    Chebyshev degree         : {}", config.solver.chebyshev_degree);
        println!(
            "    Chebyshev spectrum B*A   : [{:.6e}, {:.6e}]",
            solve_stats.chebyshev_lambda_min,
            solve_stats.chebyshev_lambda_max
        );
    }
    println!("    RCM bandwidth            : {} -> {}", bw_before, bw_after);
    println!("    Matrix-Free GPU時間      : {:.6} s", solve_time);
    println!("    要素数 / 節点数 / DOF    : {} / {} / {}", num_elements, num_nodes, num_dofs);
    println!("======================================================================");

    // 実行後に機械的・人手の両方で検証できるよう、主要指標をファイルにも保存する。
    let solver_variant = if solver_kind == "pcg" {
        format!(
            "reliable_true_residual_no_periodic_restart_{}",
            config.solver.preconditioner
        )
    } else {
        format!(
            "right_preconditioned_fgmres_restart_{}_mgs{}_{}",
            config.solver.fgmres_restart,
            if config.solver.fgmres_reorthogonalize { "2" } else { "1" },
            config.solver.preconditioner
        )
    };
    let validation_report = format!(
        concat!(
            "mf_solver validation report v9\n",
            "============================================================\n",
            "mesh_file={}\n",
            "gradient_convention=J_inverse_row_ref_col_phys\n",
            "tet10_input_ordering=gmsh_edges_01_12_20_03_23_13\n",
            "tet10_vtk_permutation=0,1,2,3,4,5,6,7,9,8\n",
            "jacobian_positive_orientation_elements={}\n",
            "jacobian_negative_orientation_elements={}\n",
            "jacobian_min_abs_detJ={:.16e}\n",
            "jacobian_max_abs_detJ={:.16e}\n",
            "solver_type={}\n",
            "solver_variant={}\n",
            "preconditioner={}\n",
            "schwarz_core_nodes={}\n",
            "schwarz_overlap_nodes={}\n",
            "schwarz_diagonal_shift={:.16e}\n",
            "deflation_base={}\n",
            "deflation_basis={}\n",
            "chebyshev_degree={}\n",
            "chebyshev_lambda_min_config={:.16e}\n",
            "chebyshev_lambda_max_config={:.16e}\n",
            "chebyshev_lambda_min_ratio={:.16e}\n",
            "chebyshev_power_iterations={}\n",
            "chebyshev_lambda_max_safety={:.16e}\n",
            "chebyshev_lambda_min_resolved={:.16e}\n",
            "chebyshev_lambda_max_resolved={:.16e}\n",
            "fgmres_restart={}\n",
            "fgmres_reorthogonalize={}\n",
            "elements={}\n",
            "nodes={}\n",
            "dofs={}\n",
            "solver_converged={}\n",
            "solver_iterations={}\n",
            "solver_relative_residual={:.16e}\n",
            "solver_tolerance={:.16e}\n",
            "load_consistency_relative_error={:.16e}\n",
            "force_equilibrium_relative_error={:.16e}\n",
            "moment_equilibrium_relative_error={:.16e}\n",
            "free_dof_residual_relative_error={:.16e}\n",
            "energy_relative_error={:.16e}\n",
            "finite_values={}\n",
            "nonnegative_strain_energy={}\n",
            "external_force={:+.16e},{:+.16e},{:+.16e}\n",
            "reaction_force={:+.16e},{:+.16e},{:+.16e}\n",
            "force_residual={:+.16e},{:+.16e},{:+.16e}\n",
            "external_moment={:+.16e},{:+.16e},{:+.16e}\n",
            "reaction_moment={:+.16e},{:+.16e},{:+.16e}\n",
            "moment_residual={:+.16e},{:+.16e},{:+.16e}\n",
            "strain_energy_J={:.16e}\n",
            "applied_work_J={:.16e}\n",
            "reaction_work_J={:.16e}\n",
            "max_displacement_m={:.16e}\n",
            "max_displacement_gmsh_node={}\n",
            "max_abs_uy_m={:.16e}\n",
            "max_abs_uy_gmsh_node={}\n",
            "max_von_mises_Pa={:.16e}\n",
            "overall_validation={}\n"
        ),
        config.input.mesh_file,
        jacobian_diag.positive_orientation_elements,
        jacobian_diag.negative_orientation_elements,
        jacobian_diag.min_abs_det_j,
        jacobian_diag.max_abs_det_j,
        solver_kind,
        solver_variant,
        config.solver.preconditioner,
        config.solver.schwarz_core_nodes,
        config.solver.schwarz_overlap_nodes,
        config.solver.schwarz_diagonal_shift,
        config.solver.deflation_base,
        config.solver.deflation_basis,
        config.solver.chebyshev_degree,
        config.solver.chebyshev_lambda_min,
        config.solver.chebyshev_lambda_max,
        config.solver.chebyshev_lambda_min_ratio,
        config.solver.chebyshev_power_iterations,
        config.solver.chebyshev_lambda_max_safety,
        solve_stats.chebyshev_lambda_min,
        solve_stats.chebyshev_lambda_max,
        config.solver.fgmres_restart,
        config.solver.fgmres_reorthogonalize,
        num_elements,
        num_nodes,
        num_dofs,
        solve_stats.converged,
        solve_stats.iterations,
        solve_stats.final_relative_residual,
        verification_tol,
        load_sum_rel,
        equilibrium_rel,
        moment_equilibrium_rel,
        free_residual_rel,
        energy_balance_rel,
        finite_pass,
        energy_positive_pass,
        total_applied_force[0],
        total_applied_force[1],
        total_applied_force[2],
        rx_sum,
        ry_sum,
        rz_sum,
        equilibrium[0],
        equilibrium[1],
        equilibrium[2],
        applied_moment[0],
        applied_moment[1],
        applied_moment[2],
        reaction_moment[0],
        reaction_moment[1],
        reaction_moment[2],
        moment_equilibrium[0],
        moment_equilibrium[1],
        moment_equilibrium[2],
        strain_energy,
        applied_work,
        reaction_work,
        max_u_norm,
        internal_to_gmsh_tag[new_to_old[max_u_node]],
        max_uy,
        internal_to_gmsh_tag[new_to_old[max_uy_node]],
        max_vm,
        if overall_pass { "PASS" } else { "WARN/FAIL" },
    );
    match std::fs::write(&config.output.validation_report_file, validation_report) {
        Ok(_) => println!("  ✅ 検証レポート '{}' を出力しました。", config.output.validation_report_file),
        Err(e) => eprintln!("  ⚠️ 検証レポート出力エラー: {}", e),
    }

    if let Err(e) = export_vtu_advanced(
        &config.output.vtu_file,
        &rcm_nodes,
        &rcm_elements,
        nodes_per_elem,
        &u,
        &von_mises,
        num_nodes,
        num_elements,
    ) {
        eprintln!("❌ VTK出力エラー: {}", e);
    } else {
        println!(
            "  ✅ 結果ファイル '{}' を出力しました！",
            config.output.vtu_file
        );
    }
}
