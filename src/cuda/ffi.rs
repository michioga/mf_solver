use std::ffi::c_void;

unsafe extern "C" {
    pub fn launch_matrix_free_matvec_tet10(
        d_nodes: *const f64, d_elements: *const i32, d_p: *const f64, d_y: *mut f64,
        d_bc_mask: *const i32, num_elements: i32, E: f64, nu: f64, stream: *mut c_void,
    );
    pub fn launch_compute_block_diag_tet10(
        d_nodes: *const f64, d_elements: *const i32, d_diag: *mut f64,
        num_elements: i32, E: f64, nu: f64, stream: *mut c_void,
    );
    pub fn launch_invert_block_diag(d_diag: *mut f64, bc_mask: *const i32, num_nodes: i32, stream: *mut c_void);
    pub fn launch_dot_product(d_a: *const f64, d_b: *const f64, d_mask: *const i32, d_res: *mut f64, n: i32, stream: *mut c_void);
    pub fn launch_update_p(d_p: *mut f64, d_z: *const f64, d_mask: *const i32, beta: f64, n: i32, stream: *mut c_void);
    pub fn launch_chebyshev_direction(d_p: *mut f64, d_z: *const f64, d_mask: *const i32, alpha: f64, beta: f64, n: i32, stream: *mut c_void);
    pub fn launch_axpy_masked(d_y: *mut f64, d_x: *const f64, d_mask: *const i32, alpha: f64, n: i32, stream: *mut c_void);
    pub fn launch_scaled_copy_masked(d_dst: *mut f64, d_src: *const f64, d_mask: *const i32, alpha: f64, n: i32, stream: *mut c_void);
    pub fn launch_init_r_z_p_block(d_r: *mut f64, d_z: *mut f64, d_p: *mut f64, d_b: *const f64, d_diag: *const f64, d_mask: *const i32, num_nodes: i32, stream: *mut c_void);
    pub fn launch_update_x_r_z_block(d_x: *mut f64, d_r: *mut f64, d_z: *mut f64, d_p: *const f64, d_Ap: *const f64, d_diag: *const f64, d_mask: *const i32, alpha: f64, num_nodes: i32, stream: *mut c_void);
    pub fn launch_compute_initial_residual(r: *mut f64, b: *const f64, Ax: *const f64, bc_mask: *const i32, n: i32, stream: *mut c_void);
    pub fn launch_apply_block_diag(d_dst: *mut f64, d_src: *const f64, d_diag: *const f64, d_bc_mask: *const i32, num_nodes: i32, stream: *mut c_void);
    pub fn launch_update_x_r(d_x: *mut f64, d_r: *mut f64, d_p: *const f64, d_ap: *const f64, d_mask: *const i32, alpha: f64, n: i32, stream: *mut c_void);
    pub fn launch_apply_schwarz_cholesky(d_dst: *mut f64, d_src: *const f64, d_chol: *const f64, d_patch_start_node: *const i32, d_patch_node_count: *const i32, d_dof_weight: *const f64, d_workspace: *mut f64, d_bc_mask: *const i32, num_patches: i32, max_patch_dofs: i32, stream: *mut c_void);
    pub fn launch_project_basis(d_basis: *const f64, d_src: *const f64, d_coeff: *mut f64, m: i32, n: i32, stream: *mut c_void);
    pub fn launch_small_dense_matvec(d_a: *const f64, d_x: *const f64, d_y: *mut f64, m: i32, stream: *mut c_void);
    pub fn launch_add_basis_combination(d_dst: *mut f64, d_basis: *const f64, d_alpha: *const f64, d_bc_mask: *const i32, m: i32, n: i32, stream: *mut c_void);
}
