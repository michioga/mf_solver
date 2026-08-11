// src/config.rs
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub input: InputConfig,
    pub material: MaterialConfig,
    pub boundary_conditions: BoundaryConfig,
    #[serde(default)]
    pub solver: SolverConfig,
    #[serde(default)]
    pub output: OutputConfig,
}

#[derive(Debug, Deserialize)]
pub struct InputConfig {
    #[serde(default = "default_mesh")]
    pub mesh_file: String,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            mesh_file: default_mesh(),
        }
    }
}

fn default_mesh() -> String {
    "model.msh".to_string()
}

#[derive(Debug, Deserialize)]
pub struct MaterialConfig {
    pub youngs_modulus: f64,
    pub poissons_ratio: f64,
}

#[derive(Debug, Deserialize)]
pub struct BoundaryConfig {
    #[serde(default)]
    pub fix: Vec<FixCondition>,
    #[serde(default)]
    pub load: Vec<LoadCondition>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct FixCondition {
    pub name: String,
    pub dofs: Vec<String>, // "x", "y", "z"
    #[serde(default)]
    pub value: Vec<f64>, // 指定変位 [m]
}

#[derive(Debug, Deserialize, Clone)]
pub struct LoadCondition {
    pub name: String,
    #[serde(default = "default_load_type")]
    pub r#type: String, // "total_force"
    pub force: Option<Vec<f64>>, // [Fx, Fy, Fz] ベクトル [N]
}

fn default_load_type() -> String {
    "total_force".to_string()
}

#[derive(Debug, Deserialize)]
pub struct SolverConfig {
    /// Krylov solver: "pcg" (or "cg") / "fgmres" (or "gmres")
    #[serde(default = "default_solver_type")]
    pub r#type: String,
    #[serde(default = "default_max_iter")]
    pub max_iterations: usize,
    #[serde(default = "default_tol")]
    pub tolerance: f64,
    /// Restart length for FGMRES. Ignored by PCG.
    #[serde(default = "default_fgmres_restart")]
    pub fgmres_restart: usize,
    /// Perform a second Modified Gram-Schmidt pass in FGMRES.
    #[serde(default = "default_fgmres_reorthogonalize")]
    pub fgmres_reorthogonalize: bool,

    /// Preconditioner: block_jacobi / chebyshev / schwarz / deflation.
    /// For deflation, deflation_base selects block_jacobi / chebyshev / schwarz.
    #[serde(default = "default_preconditioner")]
    pub preconditioner: String,

    /// RCM-contiguous additive Schwarz core size [nodes].
    #[serde(default = "default_schwarz_core_nodes")]
    pub schwarz_core_nodes: usize,
    /// Number of RCM-neighbour nodes added to each side of a Schwarz core.
    #[serde(default = "default_schwarz_overlap_nodes")]
    pub schwarz_overlap_nodes: usize,
    /// Relative diagonal shift used only if a local Schwarz Cholesky factor needs stabilization.
    #[serde(default = "default_schwarz_diagonal_shift")]
    pub schwarz_diagonal_shift: f64,

    /// Matrix-Free Chebyshev polynomial degree. 1 is scaled Block-Jacobi.
    #[serde(default = "default_chebyshev_degree")]
    pub chebyshev_degree: usize,
    /// Explicit lower spectral bound for B*A. <= 0 means lambda_max * ratio.
    #[serde(default)]
    pub chebyshev_lambda_min: f64,
    /// Explicit upper spectral bound for B*A. <= 0 enables GPU power iteration.
    #[serde(default)]
    pub chebyshev_lambda_max: f64,
    /// Automatic lambda_min / lambda_max ratio. Used when lambda_min <= 0.
    #[serde(default = "default_chebyshev_lambda_min_ratio")]
    pub chebyshev_lambda_min_ratio: f64,
    /// Matrix-Free power iterations used to estimate lambda_max.
    #[serde(default = "default_chebyshev_power_iterations")]
    pub chebyshev_power_iterations: usize,
    /// Safety multiplier applied to the automatically estimated lambda_max.
    #[serde(default = "default_chebyshev_lambda_max_safety")]
    pub chebyshev_lambda_max_safety: f64,

    /// Coarse basis for deflation: rigid (6 candidate modes) / linear (12 candidate modes).
    #[serde(default = "default_deflation_basis")]
    pub deflation_basis: String,
    /// Base preconditioner combined additively with deflation: block_jacobi / chebyshev / schwarz.
    #[serde(default = "default_deflation_base")]
    pub deflation_base: String,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            r#type: default_solver_type(),
            max_iterations: default_max_iter(),
            tolerance: default_tol(),
            fgmres_restart: default_fgmres_restart(),
            fgmres_reorthogonalize: default_fgmres_reorthogonalize(),
            preconditioner: default_preconditioner(),
            schwarz_core_nodes: default_schwarz_core_nodes(),
            schwarz_overlap_nodes: default_schwarz_overlap_nodes(),
            schwarz_diagonal_shift: default_schwarz_diagonal_shift(),
            chebyshev_degree: default_chebyshev_degree(),
            chebyshev_lambda_min: 0.0,
            chebyshev_lambda_max: 0.0,
            chebyshev_lambda_min_ratio: default_chebyshev_lambda_min_ratio(),
            chebyshev_power_iterations: default_chebyshev_power_iterations(),
            chebyshev_lambda_max_safety: default_chebyshev_lambda_max_safety(),
            deflation_basis: default_deflation_basis(),
            deflation_base: default_deflation_base(),
        }
    }
}

fn default_solver_type() -> String {
    "pcg".to_string()
}

fn default_fgmres_restart() -> usize {
    50
}

fn default_fgmres_reorthogonalize() -> bool {
    true
}

fn default_preconditioner() -> String {
    "block_jacobi".to_string()
}

fn default_schwarz_core_nodes() -> usize {
    16
}

fn default_schwarz_overlap_nodes() -> usize {
    4
}

fn default_schwarz_diagonal_shift() -> f64 {
    1.0e-12
}

fn default_chebyshev_degree() -> usize {
    3
}

fn default_chebyshev_lambda_min_ratio() -> f64 {
    0.10
}

fn default_chebyshev_power_iterations() -> usize {
    20
}

fn default_chebyshev_lambda_max_safety() -> f64 {
    1.20
}

fn default_deflation_basis() -> String {
    "rigid".to_string()
}

fn default_deflation_base() -> String {
    "block_jacobi".to_string()
}

fn default_max_iter() -> usize {
    15000
}
fn default_tol() -> f64 {
    1e-5
}

#[derive(Debug, Deserialize)]
pub struct OutputConfig {
    #[serde(default = "default_vtu")]
    pub vtu_file: String,
    #[serde(default = "default_validation_report")]
    pub validation_report_file: String,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            vtu_file: default_vtu(),
            validation_report_file: default_validation_report(),
        }
    }
}

fn default_vtu() -> String {
    "result.vtu".to_string()
}

fn default_validation_report() -> String {
    "validation_report.txt".to_string()
}

impl Config {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_ref = path.as_ref();
        if !path_ref.exists() {
            return Err(format!(
                "制御ファイル '{}' がカレントディレクトリに見つかりません。\n`mf_solver.toml` を作成してください。",
                path_ref.display()
            ));
        }

        let content =
            fs::read_to_string(path_ref).map_err(|e| format!("ファイル読み込みエラー: {}", e))?;

        toml::from_str(&content)
            .map_err(|e| format!("TOML構文パースエラー ({}): {}", path_ref.display(), e))
    }
}
