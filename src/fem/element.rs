//! Tet10 element utilities shared by experimental preconditioners.
//!
//! IMPORTANT Jacobian convention:
//!   J(alpha,i) = dx_i / dxi_alpha
//! therefore grad_x N = J^{-1} grad_xi N.

fn tet10_shape_gradients(r: f64, s: f64, t: f64) -> ([f64; 10], [f64; 10], [f64; 10]) {
    let l1 = 1.0 - r - s - t;
    let l2 = r;
    let l3 = s;
    let l4 = t;
    let mut dndr = [0.0; 10];
    let mut dnds = [0.0; 10];
    let mut dndt = [0.0; 10];
    dndr[0] = 1.0 - 4.0 * l1;
    dnds[0] = 1.0 - 4.0 * l1;
    dndt[0] = 1.0 - 4.0 * l1;
    dndr[1] = 4.0 * l2 - 1.0;
    dnds[2] = 4.0 * l3 - 1.0;
    dndt[3] = 4.0 * l4 - 1.0;
    dndr[4] = 4.0 * (l1 - l2);
    dnds[4] = -4.0 * l2;
    dndt[4] = -4.0 * l2;
    dndr[5] = 4.0 * l3;
    dnds[5] = 4.0 * l2;
    dndr[6] = -4.0 * l3;
    dnds[6] = 4.0 * (l1 - l3);
    dndt[6] = -4.0 * l3;
    dndr[7] = -4.0 * l4;
    dnds[7] = -4.0 * l4;
    dndt[7] = 4.0 * (l1 - l4);
    // Gmsh Tet10 ordering: node 8 -> edge (2,3) = L3*L4,
    // node 9 -> edge (1,3) = L2*L4 (0-based vertex numbering).
    dnds[8] = 4.0 * l4;
    dndt[8] = 4.0 * l3;
    dndr[9] = 4.0 * l4;
    dndt[9] = 4.0 * l2;
    (dndr, dnds, dndt)
}

fn quadrature_point(ia: usize, ib: usize, ic: usize) -> (f64, f64, f64, f64) {
    let q = [
        0.112701665379258311482073460021760,
        0.5,
        0.887298334620741688517926539978240,
    ];
    let w = [
        0.277777777777777777777777777777778,
        0.444444444444444444444444444444444,
        0.277777777777777777777777777777778,
    ];
    let a = q[ia];
    let b = q[ib];
    let c = q[ic];
    let om_a = 1.0 - a;
    let om_b = 1.0 - b;
    let r = a;
    let s = om_a * b;
    let t = om_a * om_b * c;
    let weight = w[ia] * w[ib] * w[ic] * om_a * om_a * om_b;
    (r, s, t, weight)
}


#[derive(Debug, Clone, Copy)]
pub struct Tet10JacobianDiagnostics {
    pub positive_orientation_elements: usize,
    pub negative_orientation_elements: usize,
    pub min_abs_det_j: f64,
    pub max_abs_det_j: f64,
}

/// Validate the Tet10 geometry mapping at every quadrature point.
///
/// A consistently negative det(J) is accepted: it denotes the opposite local
/// orientation of the connectivity, not a geometrically inverted element by
/// itself.  What is invalid for a curved Tet10 is a zero/non-finite Jacobian or
/// a sign change of det(J) inside one element.  The solver uses signed det(J)
/// for J^{-1} and |det(J)| for the physical volume measure.
pub fn validate_tet10_jacobians(
    nodes: &[f64],
    elements: &[i32],
    num_elements: usize,
) -> Result<Tet10JacobianDiagnostics, String> {
    let eps = 1.0e-14f64;
    let mut positive_orientation_elements = 0usize;
    let mut negative_orientation_elements = 0usize;
    let mut min_abs_det_j = f64::INFINITY;
    let mut max_abs_det_j = 0.0f64;

    for elem in 0..num_elements {
        let conn = &elements[elem * 10..elem * 10 + 10];
        let mut x = [0.0f64; 10];
        let mut y = [0.0f64; 10];
        let mut z = [0.0f64; 10];
        for i in 0..10 {
            let nid = conn[i] as usize;
            x[i] = nodes[nid * 3];
            y[i] = nodes[nid * 3 + 1];
            z[i] = nodes[nid * 3 + 2];
        }

        let mut has_pos = false;
        let mut has_neg = false;
        for ia in 0..3 {
            for ib in 0..3 {
                for ic in 0..3 {
                    let (r, s, t, _) = quadrature_point(ia, ib, ic);
                    let (dndr, dnds, dndt) = tet10_shape_gradients(r, s, t);
                    let mut j00 = 0.0; let mut j01 = 0.0; let mut j02 = 0.0;
                    let mut j10 = 0.0; let mut j11 = 0.0; let mut j12 = 0.0;
                    let mut j20 = 0.0; let mut j21 = 0.0; let mut j22 = 0.0;
                    for i in 0..10 {
                        j00 += dndr[i] * x[i]; j01 += dndr[i] * y[i]; j02 += dndr[i] * z[i];
                        j10 += dnds[i] * x[i]; j11 += dnds[i] * y[i]; j12 += dnds[i] * z[i];
                        j20 += dndt[i] * x[i]; j21 += dndt[i] * y[i]; j22 += dndt[i] * z[i];
                    }
                    let det = j00 * (j11 * j22 - j12 * j21)
                        - j01 * (j10 * j22 - j12 * j20)
                        + j02 * (j10 * j21 - j11 * j20);
                    if !det.is_finite() || det.abs() <= eps {
                        return Err(format!(
                            "element {elem}: degenerate/non-finite Tet10 Jacobian detJ={det:.6e}"
                        ));
                    }
                    min_abs_det_j = min_abs_det_j.min(det.abs());
                    max_abs_det_j = max_abs_det_j.max(det.abs());
                    if det > 0.0 { has_pos = true; } else { has_neg = true; }
                }
            }
        }
        if has_pos && has_neg {
            return Err(format!(
                "element {elem}: detJ changes sign inside the Tet10 element (curved/inverted mapping)"
            ));
        }
        if has_neg {
            negative_orientation_elements += 1;
        } else {
            positive_orientation_elements += 1;
        }
    }

    Ok(Tet10JacobianDiagnostics {
        positive_orientation_elements,
        negative_orientation_elements,
        min_abs_det_j,
        max_abs_det_j,
    })
}

/// Build a 30x30 Tet10 element stiffness matrix in row-major storage.
/// The same 27-point Duffy/Gauss rule and Jacobian convention as the CUDA
/// matrix-free operator are used so Schwarz local matrices remain consistent
/// with the fine operator.
pub fn tet10_element_stiffness(
    nodes: &[f64],
    elem_nodes: &[i32],
    youngs_modulus: f64,
    poissons_ratio: f64,
) -> Result<[f64; 900], String> {
    if elem_nodes.len() != 10 {
        return Err(format!("Tet10 connectivity must have 10 nodes, got {}", elem_nodes.len()));
    }

    let mut x = [0.0f64; 10];
    let mut y = [0.0f64; 10];
    let mut z = [0.0f64; 10];
    for i in 0..10 {
        let nid = elem_nodes[i] as usize;
        x[i] = nodes[nid * 3];
        y[i] = nodes[nid * 3 + 1];
        z[i] = nodes[nid * 3 + 2];
    }

    let e = youngs_modulus;
    let nu = poissons_ratio;
    let c = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let c1 = c * (1.0 - nu);
    let c2 = c * nu;
    let c3 = c * (1.0 - 2.0 * nu) * 0.5;

    let mut ke = [0.0f64; 900];

    for ia in 0..3 {
        for ib in 0..3 {
            for ic in 0..3 {
                let (r, s, t, weight) = quadrature_point(ia, ib, ic);
                let (dndr, dnds, dndt) = tet10_shape_gradients(r, s, t);

                let mut j00 = 0.0;
                let mut j01 = 0.0;
                let mut j02 = 0.0;
                let mut j10 = 0.0;
                let mut j11 = 0.0;
                let mut j12 = 0.0;
                let mut j20 = 0.0;
                let mut j21 = 0.0;
                let mut j22 = 0.0;
                for i in 0..10 {
                    j00 += dndr[i] * x[i];
                    j01 += dndr[i] * y[i];
                    j02 += dndr[i] * z[i];
                    j10 += dnds[i] * x[i];
                    j11 += dnds[i] * y[i];
                    j12 += dnds[i] * z[i];
                    j20 += dndt[i] * x[i];
                    j21 += dndt[i] * y[i];
                    j22 += dndt[i] * z[i];
                }

                let det = j00 * (j11 * j22 - j12 * j21)
                    - j01 * (j10 * j22 - j12 * j20)
                    + j02 * (j10 * j21 - j11 * j20);
                if !det.is_finite() || det.abs() <= 1.0e-14 {
                    return Err(format!("degenerate Tet10 Jacobian detJ={det:.6e}"));
                }
                // det(J) is signed because element connectivity can be consistently
                // orientation-reversed.  The inverse Jacobian must retain that sign,
                // while the physical integration measure is |det(J)| dxi.
                let inv_det = 1.0 / det;
                let ij00 = (j11 * j22 - j12 * j21) * inv_det;
                let ij01 = (j02 * j21 - j01 * j22) * inv_det;
                let ij02 = (j01 * j12 - j02 * j11) * inv_det;
                let ij10 = (j12 * j20 - j10 * j22) * inv_det;
                let ij11 = (j00 * j22 - j02 * j20) * inv_det;
                let ij12 = (j02 * j10 - j00 * j12) * inv_det;
                let ij20 = (j10 * j21 - j11 * j20) * inv_det;
                let ij21 = (j01 * j20 - j00 * j21) * inv_det;
                let ij22 = (j00 * j11 - j01 * j10) * inv_det;

                let mut gx = [0.0f64; 10];
                let mut gy = [0.0f64; 10];
                let mut gz = [0.0f64; 10];
                for i in 0..10 {
                    gx[i] = ij00 * dndr[i] + ij01 * dnds[i] + ij02 * dndt[i];
                    gy[i] = ij10 * dndr[i] + ij11 * dnds[i] + ij12 * dndt[i];
                    gz[i] = ij20 * dndr[i] + ij21 * dnds[i] + ij22 * dndt[i];
                }

                let wd = det.abs() * weight;
                for i in 0..10 {
                    let ix = i * 3;
                    let dxi = gx[i];
                    let dyi = gy[i];
                    let dzi = gz[i];
                    for j in 0..10 {
                        let jx = j * 3;
                        let dxj = gx[j];
                        let dyj = gy[j];
                        let dzj = gz[j];

                        let kxx = (c1 * dxi * dxj + c3 * (dyi * dyj + dzi * dzj)) * wd;
                        let kxy = (c2 * dxi * dyj + c3 * dyi * dxj) * wd;
                        let kxz = (c2 * dxi * dzj + c3 * dzi * dxj) * wd;
                        let kyx = (c2 * dyi * dxj + c3 * dxi * dyj) * wd;
                        let kyy = (c1 * dyi * dyj + c3 * (dxi * dxj + dzi * dzj)) * wd;
                        let kyz = (c2 * dyi * dzj + c3 * dzi * dyj) * wd;
                        let kzx = (c2 * dzi * dxj + c3 * dxi * dzj) * wd;
                        let kzy = (c2 * dzi * dyj + c3 * dyi * dzj) * wd;
                        let kzz = (c1 * dzi * dzj + c3 * (dxi * dxj + dyi * dyj)) * wd;

                        ke[(ix + 0) * 30 + (jx + 0)] += kxx;
                        ke[(ix + 0) * 30 + (jx + 1)] += kxy;
                        ke[(ix + 0) * 30 + (jx + 2)] += kxz;
                        ke[(ix + 1) * 30 + (jx + 0)] += kyx;
                        ke[(ix + 1) * 30 + (jx + 1)] += kyy;
                        ke[(ix + 1) * 30 + (jx + 2)] += kyz;
                        ke[(ix + 2) * 30 + (jx + 0)] += kzx;
                        ke[(ix + 2) * 30 + (jx + 1)] += kzy;
                        ke[(ix + 2) * 30 + (jx + 2)] += kzz;
                    }
                }
            }
        }
    }

    Ok(ke)
}
