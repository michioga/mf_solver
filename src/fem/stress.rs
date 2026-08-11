// src/fem/stress.rs

fn tet10_shape_gradients(r: f64, s: f64, t: f64) -> ([f64; 10], [f64; 10], [f64; 10]) {
    let l1 = 1.0 - r - s - t;
    let l2 = r;
    let l3 = s;
    let l4 = t;
    let mut dndr = [0.0; 10];
    let mut dnds = [0.0; 10];
    let mut dndt = [0.0; 10];
    dndr[0] = 1.0 - 4.0*l1; dnds[0] = 1.0 - 4.0*l1; dndt[0] = 1.0 - 4.0*l1;
    dndr[1] = 4.0*l2 - 1.0;
    dnds[2] = 4.0*l3 - 1.0;
    dndt[3] = 4.0*l4 - 1.0;
    dndr[4] = 4.0*(l1-l2); dnds[4] = -4.0*l2; dndt[4] = -4.0*l2;
    dndr[5] = 4.0*l3; dnds[5] = 4.0*l2;
    dndr[6] = -4.0*l3; dnds[6] = 4.0*(l1-l3); dndt[6] = -4.0*l3;
    dndr[7] = -4.0*l4; dnds[7] = -4.0*l4; dndt[7] = 4.0*(l1-l4);
    // Gmsh Tet10 ordering: node 8 -> edge (2,3) = L3*L4,
    // node 9 -> edge (1,3) = L2*L4 (0-based vertex numbering).
    dnds[8] = 4.0*l4; dndt[8] = 4.0*l3;
    dndr[9] = 4.0*l4; dndt[9] = 4.0*l2;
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
    let s = om_a*b;
    let t = om_a*om_b*c;
    let weight = w[ia]*w[ib]*w[ic]*om_a*om_a*om_b;
    (r, s, t, weight)
}

pub fn compute_von_mises_stress(
    nodes: &[f64], elements: &[i32], u: &[f64], num_elements: usize, e: f64, nu: f64,
) -> Vec<f64> {
    let mut von_mises = vec![0.0; num_elements];
    let c = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let c1 = c * (1.0 - nu);
    let c2 = c * nu;
    let c3 = c * (1.0 - 2.0 * nu) * 0.5;

    for elem in 0..num_elements {
        let mut x = [0.0; 10]; let mut y = [0.0; 10]; let mut z = [0.0; 10];
        let mut ux = [0.0; 10]; let mut uy = [0.0; 10]; let mut uz = [0.0; 10];
        for j in 0..10 {
            let node_id = elements[elem*10+j] as usize;
            x[j] = nodes[node_id*3]; y[j] = nodes[node_id*3+1]; z[j] = nodes[node_id*3+2];
            ux[j] = u[node_id*3]; uy[j] = u[node_id*3+1]; uz[j] = u[node_id*3+2];
        }

        let mut weighted_mises = 0.0;
        let mut total_weight = 0.0;
        for ia in 0..3 { for ib in 0..3 { for ic in 0..3 {
            let (r,s,t,weight) = quadrature_point(ia,ib,ic);
            let (dndr,dnds,dndt) = tet10_shape_gradients(r,s,t);
            let mut j00=0.0; let mut j01=0.0; let mut j02=0.0;
            let mut j10=0.0; let mut j11=0.0; let mut j12=0.0;
            let mut j20=0.0; let mut j21=0.0; let mut j22=0.0;
            for j in 0..10 {
                j00 += dndr[j]*x[j]; j01 += dndr[j]*y[j]; j02 += dndr[j]*z[j];
                j10 += dnds[j]*x[j]; j11 += dnds[j]*y[j]; j12 += dnds[j]*z[j];
                j20 += dndt[j]*x[j]; j21 += dndt[j]*y[j]; j22 += dndt[j]*z[j];
            }
            let raw_det_j = j00*(j11*j22-j12*j21)-j01*(j10*j22-j12*j20)+j02*(j10*j21-j11*j20);
            if !raw_det_j.is_finite() || raw_det_j.abs() <= 1e-14 {
                continue;
            }
            let inv_det_j = 1.0/raw_det_j;
            let ij00=(j11*j22-j12*j21)*inv_det_j; let ij01=(j02*j21-j01*j22)*inv_det_j; let ij02=(j01*j12-j02*j11)*inv_det_j;
            let ij10=(j12*j20-j10*j22)*inv_det_j; let ij11=(j00*j22-j02*j20)*inv_det_j; let ij12=(j02*j10-j00*j12)*inv_det_j;
            let ij20=(j10*j21-j11*j20)*inv_det_j; let ij21=(j01*j20-j00*j21)*inv_det_j; let ij22=(j00*j11-j01*j10)*inv_det_j;

            let mut ex=0.0; let mut ey=0.0; let mut ez=0.0;
            let mut gxy=0.0; let mut gyz=0.0; let mut gzx=0.0;
            for j in 0..10 {
                // Jacobian storage is J(alpha,i)=dx_i/dxi_alpha, so
                // grad_x N = J^{-1} grad_xi N (NOT J^{-T}).
                let dndx=ij00*dndr[j]+ij01*dnds[j]+ij02*dndt[j];
                let dndy=ij10*dndr[j]+ij11*dnds[j]+ij12*dndt[j];
                let dndz=ij20*dndr[j]+ij21*dnds[j]+ij22*dndt[j];
                ex += dndx*ux[j]; ey += dndy*uy[j]; ez += dndz*uz[j];
                gxy += dndy*ux[j]+dndx*uy[j];
                gyz += dndz*uy[j]+dndy*uz[j];
                gzx += dndz*ux[j]+dndx*uz[j];
            }
            let sx=c1*ex+c2*ey+c2*ez;
            let sy=c2*ex+c1*ey+c2*ez;
            let sz=c2*ex+c2*ey+c1*ez;
            let txy=c3*gxy; let tyz=c3*gyz; let tzx=c3*gzx;
            let mises_sq=((sx-sy).powi(2)+(sy-sz).powi(2)+(sz-sx).powi(2)+6.0*(txy.powi(2)+tyz.powi(2)+tzx.powi(2)))/2.0;
            // Connectivity may be consistently orientation-reversed.  Keep the
            // signed determinant in J^{-1}, but use |detJ| as the physical measure.
            let q_weight = raw_det_j.abs()*weight;
            weighted_mises += mises_sq.max(0.0).sqrt()*q_weight;
            total_weight += q_weight;
        }}}
        von_mises[elem] = if total_weight > 0.0 { weighted_mises/total_weight } else { 0.0 };
    }
    von_mises
}
