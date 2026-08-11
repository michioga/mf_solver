// src/cuda/matrix_free.cu
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

// 3x3x3 Gauss-Legendre quadrature on the unit cube mapped to the reference tetrahedron
// r=a, s=(1-a)b, t=(1-a)(1-b)c, |d(r,s,t)/d(a,b,c)|=(1-a)^2(1-b).
// This 27-point Duffy rule gives substantially higher integration accuracy than the
// former 4-point rule. For a general curved isoparametric Tet10, B^T D B det(J) is
// not a finite-degree polynomial because J^{-1} varies with position, so this rule
// should be regarded as robust higher-order quadrature rather than universally exact.
__device__ __forceinline__ void tet10_shape_gradients(
    double r, double s, double t,
    double* dN_dr, double* dN_ds, double* dN_dt
) {
    const double L1 = 1.0 - r - s - t;
    const double L2 = r, L3 = s, L4 = t;

    dN_dr[0] = 1.0 - 4.0 * L1;   dN_ds[0] = 1.0 - 4.0 * L1;   dN_dt[0] = 1.0 - 4.0 * L1;
    dN_dr[1] = 4.0 * L2 - 1.0;   dN_ds[1] = 0.0;              dN_dt[1] = 0.0;
    dN_dr[2] = 0.0;              dN_ds[2] = 4.0 * L3 - 1.0;   dN_dt[2] = 0.0;
    dN_dr[3] = 0.0;              dN_ds[3] = 0.0;              dN_dt[3] = 4.0 * L4 - 1.0;
    dN_dr[4] = 4.0 * (L1 - L2);  dN_ds[4] = -4.0 * L2;        dN_dt[4] = -4.0 * L2;
    dN_dr[5] = 4.0 * L3;         dN_ds[5] = 4.0 * L2;         dN_dt[5] = 0.0;
    dN_dr[6] = -4.0 * L3;        dN_ds[6] = 4.0 * (L1 - L3);  dN_dt[6] = -4.0 * L3;
    dN_dr[7] = -4.0 * L4;        dN_ds[7] = -4.0 * L4;        dN_dt[7] = 4.0 * (L1 - L4);
    // Gmsh Tet10 ordering: #8 is edge (2,3)=L3*L4 and #9 is edge (1,3)=L2*L4
    // in zero-based vertex numbering.  VTK uses the opposite order for these last two.
    dN_dr[8] = 0.0;              dN_ds[8] = 4.0 * L4;         dN_dt[8] = 4.0 * L3;
    dN_dr[9] = 4.0 * L4;         dN_ds[9] = 0.0;              dN_dt[9] = 4.0 * L2;
}

__device__ __forceinline__ void inverse_jacobian(
    const double* x, const double* y, const double* z,
    const double* dN_dr, const double* dN_ds, const double* dN_dt,
    double& J00, double& J01, double& J02,
    double& J10, double& J11, double& J12,
    double& J20, double& J21, double& J22,
    double& detJ,
    double& iJ00, double& iJ01, double& iJ02,
    double& iJ10, double& iJ11, double& iJ12,
    double& iJ20, double& iJ21, double& iJ22
) {
    J00 = J01 = J02 = J10 = J11 = J12 = J20 = J21 = J22 = 0.0;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        J00 += dN_dr[i] * x[i]; J01 += dN_dr[i] * y[i]; J02 += dN_dr[i] * z[i];
        J10 += dN_ds[i] * x[i]; J11 += dN_ds[i] * y[i]; J12 += dN_ds[i] * z[i];
        J20 += dN_dt[i] * x[i]; J21 += dN_dt[i] * y[i]; J22 += dN_dt[i] * z[i];
    }

    detJ = J00*(J11*J22 - J12*J21)
         - J01*(J10*J22 - J12*J20)
         + J02*(J10*J21 - J11*J20);

    // detJ is signed: a consistently reversed element orientation is admissible.
    // J^{-1} must retain the sign.  The host-side Tet10 Jacobian validation rejects
    // zero/non-finite determinants and sign changes inside a curved element.
    const double eps = 1.0e-18;
    const double safe_det = (fabs(detJ) < eps) ? (detJ < 0.0 ? -eps : eps) : detJ;
    const double invDetJ = 1.0 / safe_det;

    iJ00 = (J11*J22 - J12*J21)*invDetJ;
    iJ01 = (J02*J21 - J01*J22)*invDetJ;
    iJ02 = (J01*J12 - J02*J11)*invDetJ;
    iJ10 = (J12*J20 - J10*J22)*invDetJ;
    iJ11 = (J00*J22 - J02*J20)*invDetJ;
    iJ12 = (J02*J10 - J00*J12)*invDetJ;
    iJ20 = (J10*J21 - J11*J20)*invDetJ;
    iJ21 = (J01*J20 - J00*J21)*invDetJ;
    iJ22 = (J00*J11 - J01*J10)*invDetJ;
}

// IMPORTANT Jacobian convention used by inverse_jacobian():
//   J(alpha,i) = dx_i / dxi_alpha
// i.e. rows are (r,s,t), columns are (x,y,z). Therefore the chain rule is
//   grad_xi N = J * grad_x N
// and hence
//   grad_x N = J^{-1} * grad_xi N.
// With this storage convention, applying J^{-T} is WRONG and destroys the
// rigid-rotation null mode (detectable as a large global moment imbalance).
__device__ __forceinline__ void physical_shape_gradients(
    int i,
    const double* dN_dr, const double* dN_ds, const double* dN_dt,
    double iJ00, double iJ01, double iJ02,
    double iJ10, double iJ11, double iJ12,
    double iJ20, double iJ21, double iJ22,
    double& dN_dx, double& dN_dy, double& dN_dz
) {
    dN_dx = iJ00*dN_dr[i] + iJ01*dN_ds[i] + iJ02*dN_dt[i];
    dN_dy = iJ10*dN_dr[i] + iJ11*dN_ds[i] + iJ12*dN_dt[i];
    dN_dz = iJ20*dN_dr[i] + iJ21*dN_ds[i] + iJ22*dN_dt[i];
}

__device__ __forceinline__ void quadrature_point(
    int ia, int ib, int ic,
    double& r, double& s, double& t, double& weight
) {
    const double q[3] = {
        0.112701665379258311482073460021760,
        0.5,
        0.887298334620741688517926539978240
    };
    const double w[3] = {
        0.277777777777777777777777777777778,
        0.444444444444444444444444444444444,
        0.277777777777777777777777777777778
    };
    const double a = q[ia], b = q[ib], c = q[ic];
    const double om_a = 1.0 - a;
    const double om_b = 1.0 - b;
    r = a;
    s = om_a * b;
    t = om_a * om_b * c;
    weight = w[ia] * w[ib] * w[ic] * om_a * om_a * om_b;
}

// ----------------------------------------------------------------
// 1. Matrix-Free MatVec: y = A p (Tet10)
// ----------------------------------------------------------------
__global__ void matrix_free_matvec_tet10_kernel(
    const double* __restrict__ d_nodes,
    const int*    __restrict__ d_elements,
    const double* __restrict__ d_p,
    double*       __restrict__ d_y,
    const int*    __restrict__ d_bc_mask,
    int num_elements, double E, double nu
) {
    int elem_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_id >= num_elements) return;

    const double C = E / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double c1 = C * (1.0 - nu);
    const double c2 = C * nu;
    const double c3 = C * (1.0 - 2.0 * nu) * 0.5;

    double x[10], y_coord[10], z[10], p_elem[30];
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int node_id = d_elements[elem_id * 10 + i];
        x[i] = d_nodes[node_id * 3 + 0];
        y_coord[i] = d_nodes[node_id * 3 + 1];
        z[i] = d_nodes[node_id * 3 + 2];
        p_elem[i*3+0] = d_bc_mask[node_id*3+0] ? 0.0 : d_p[node_id*3+0];
        p_elem[i*3+1] = d_bc_mask[node_id*3+1] ? 0.0 : d_p[node_id*3+1];
        p_elem[i*3+2] = d_bc_mask[node_id*3+2] ? 0.0 : d_p[node_id*3+2];
    }

    double f_elem[30] = {0.0};

    #pragma unroll
    for (int ia = 0; ia < 3; ++ia) {
        #pragma unroll
        for (int ib = 0; ib < 3; ++ib) {
            #pragma unroll
            for (int ic = 0; ic < 3; ++ic) {
                double r, s, t, weight;
                quadrature_point(ia, ib, ic, r, s, t, weight);

                double dN_dr[10], dN_ds[10], dN_dt[10];
                tet10_shape_gradients(r, s, t, dN_dr, dN_ds, dN_dt);

                double J00,J01,J02,J10,J11,J12,J20,J21,J22,detJ;
                double iJ00,iJ01,iJ02,iJ10,iJ11,iJ12,iJ20,iJ21,iJ22;
                inverse_jacobian(x,y_coord,z,dN_dr,dN_ds,dN_dt,
                    J00,J01,J02,J10,J11,J12,J20,J21,J22,detJ,
                    iJ00,iJ01,iJ02,iJ10,iJ11,iJ12,iJ20,iJ21,iJ22);

                const double w_detJ = fabs(detJ) * weight;
                double eps_x=0.0,eps_y=0.0,eps_z=0.0,gamma_xy=0.0,gamma_yz=0.0,gamma_zx=0.0;
                double dN_dx[10],dN_dy[10],dN_dz[10];

                #pragma unroll
                for (int i=0;i<10;++i) {
                    physical_shape_gradients(i,dN_dr,dN_ds,dN_dt,
                        iJ00,iJ01,iJ02,iJ10,iJ11,iJ12,iJ20,iJ21,iJ22,
                        dN_dx[i],dN_dy[i],dN_dz[i]);
                    const double px=p_elem[i*3+0], py=p_elem[i*3+1], pz=p_elem[i*3+2];
                    eps_x += dN_dx[i]*px; eps_y += dN_dy[i]*py; eps_z += dN_dz[i]*pz;
                    gamma_xy += dN_dy[i]*px + dN_dx[i]*py;
                    gamma_yz += dN_dz[i]*py + dN_dy[i]*pz;
                    gamma_zx += dN_dz[i]*px + dN_dx[i]*pz;
                }

                const double sig_x=c1*eps_x+c2*eps_y+c2*eps_z;
                const double sig_y=c2*eps_x+c1*eps_y+c2*eps_z;
                const double sig_z=c2*eps_x+c2*eps_y+c1*eps_z;
                const double tau_xy=c3*gamma_xy, tau_yz=c3*gamma_yz, tau_zx=c3*gamma_zx;

                #pragma unroll
                for (int i=0;i<10;++i) {
                    f_elem[i*3+0] += (dN_dx[i]*sig_x+dN_dy[i]*tau_xy+dN_dz[i]*tau_zx)*w_detJ;
                    f_elem[i*3+1] += (dN_dy[i]*sig_y+dN_dx[i]*tau_xy+dN_dz[i]*tau_yz)*w_detJ;
                    f_elem[i*3+2] += (dN_dz[i]*sig_z+dN_dx[i]*tau_zx+dN_dy[i]*tau_yz)*w_detJ;
                }
            }
        }
    }

    #pragma unroll
    for (int i=0;i<10;++i) {
        const int node_id=d_elements[elem_id*10+i];
        atomicAdd(&d_y[node_id*3+0],f_elem[i*3+0]);
        atomicAdd(&d_y[node_id*3+1],f_elem[i*3+1]);
        atomicAdd(&d_y[node_id*3+2],f_elem[i*3+2]);
    }
}

// ----------------------------------------------------------------
// 2. Block-Jacobi diagonal blocks
// ----------------------------------------------------------------
__global__ void compute_block_diag_tet10_kernel(
    const double* __restrict__ d_nodes,
    const int* __restrict__ d_elements,
    double* __restrict__ d_diag,
    int num_elements, double E, double nu
) {
    int elem_id=blockIdx.x*blockDim.x+threadIdx.x;
    if(elem_id>=num_elements) return;

    const double C=E/((1.0+nu)*(1.0-2.0*nu));
    const double c1=C*(1.0-nu), c2=C*nu, c3=C*(1.0-2.0*nu)*0.5;
    double x[10],y_coord[10],z[10];
    #pragma unroll
    for(int i=0;i<10;++i){
        int node_id=d_elements[elem_id*10+i];
        x[i]=d_nodes[node_id*3+0]; y_coord[i]=d_nodes[node_id*3+1]; z[i]=d_nodes[node_id*3+2];
    }

    #pragma unroll
    for(int ia=0;ia<3;++ia){
        #pragma unroll
        for(int ib=0;ib<3;++ib){
            #pragma unroll
            for(int ic=0;ic<3;++ic){
                double r,s,t,weight;
                quadrature_point(ia,ib,ic,r,s,t,weight);
                double dN_dr[10],dN_ds[10],dN_dt[10];
                tet10_shape_gradients(r,s,t,dN_dr,dN_ds,dN_dt);
                double J00,J01,J02,J10,J11,J12,J20,J21,J22,detJ;
                double iJ00,iJ01,iJ02,iJ10,iJ11,iJ12,iJ20,iJ21,iJ22;
                inverse_jacobian(x,y_coord,z,dN_dr,dN_ds,dN_dt,
                    J00,J01,J02,J10,J11,J12,J20,J21,J22,detJ,
                    iJ00,iJ01,iJ02,iJ10,iJ11,iJ12,iJ20,iJ21,iJ22);
                const double w_detJ=fabs(detJ)*weight;

                #pragma unroll
                for(int i=0;i<10;++i){
                    double dnx,dny,dnz;
                    physical_shape_gradients(i,dN_dr,dN_ds,dN_dt,
                        iJ00,iJ01,iJ02,iJ10,iJ11,iJ12,iJ20,iJ21,iJ22, dnx,dny,dnz);
                    int node_id=d_elements[elem_id*10+i];
                    double k_xx=(c1*dnx*dnx+c3*(dny*dny+dnz*dnz))*w_detJ;
                    double k_yy=(c1*dny*dny+c3*(dnx*dnx+dnz*dnz))*w_detJ;
                    double k_zz=(c1*dnz*dnz+c3*(dnx*dnx+dny*dny))*w_detJ;
                    double k_xy=(c2+c3)*dnx*dny*w_detJ;
                    double k_yz=(c2+c3)*dny*dnz*w_detJ;
                    double k_zx=(c2+c3)*dnz*dnx*w_detJ;
                    atomicAdd(&d_diag[node_id*9+0],k_xx);
                    atomicAdd(&d_diag[node_id*9+1],k_xy);
                    atomicAdd(&d_diag[node_id*9+2],k_zx);
                    atomicAdd(&d_diag[node_id*9+3],k_xy);
                    atomicAdd(&d_diag[node_id*9+4],k_yy);
                    atomicAdd(&d_diag[node_id*9+5],k_yz);
                    atomicAdd(&d_diag[node_id*9+6],k_zx);
                    atomicAdd(&d_diag[node_id*9+7],k_yz);
                    atomicAdd(&d_diag[node_id*9+8],k_zz);
                }
            }
        }
    }
}

__global__ void invert_block_diag_kernel(double* d_diag,const int* bc_mask,int num_nodes){
    int node_id=blockIdx.x*blockDim.x+threadIdx.x;
    if(node_id>=num_nodes)return;
    int o=node_id*9;
    double a11=d_diag[o+0],a12=d_diag[o+1],a13=d_diag[o+2];
    double a21=d_diag[o+3],a22=d_diag[o+4],a23=d_diag[o+5];
    double a31=d_diag[o+6],a32=d_diag[o+7],a33=d_diag[o+8];
    if(bc_mask[node_id*3+0]){a11=1.0;a12=0.0;a13=0.0;a21=0.0;a31=0.0;}
    if(bc_mask[node_id*3+1]){a22=1.0;a12=0.0;a23=0.0;a21=0.0;a32=0.0;}
    if(bc_mask[node_id*3+2]){a33=1.0;a13=0.0;a23=0.0;a31=0.0;a32=0.0;}
    double det=a11*(a22*a33-a23*a32)-a12*(a21*a33-a23*a31)+a13*(a21*a32-a22*a31);
    if(fabs(det)<1e-14){
        d_diag[o+0]=(fabs(a11)>1e-12)?1.0/a11:1.0; d_diag[o+1]=0.0; d_diag[o+2]=0.0;
        d_diag[o+3]=0.0; d_diag[o+4]=(fabs(a22)>1e-12)?1.0/a22:1.0; d_diag[o+5]=0.0;
        d_diag[o+6]=0.0; d_diag[o+7]=0.0; d_diag[o+8]=(fabs(a33)>1e-12)?1.0/a33:1.0; return;
    }
    double invDet=1.0/det;
    d_diag[o+0]=(a22*a33-a23*a32)*invDet;
    d_diag[o+1]=-(a12*a33-a13*a32)*invDet;
    d_diag[o+2]=(a12*a23-a13*a22)*invDet;
    d_diag[o+3]=-(a21*a33-a23*a31)*invDet;
    d_diag[o+4]=(a11*a33-a13*a31)*invDet;
    d_diag[o+5]=-(a11*a23-a13*a21)*invDet;
    d_diag[o+6]=(a21*a32-a22*a31)*invDet;
    d_diag[o+7]=-(a11*a32-a12*a31)*invDet;
    d_diag[o+8]=(a11*a22-a12*a21)*invDet;
}

__global__ void dot_product_kernel(const double* a,const double* b,const int* mask,double* result,int n){
    extern __shared__ double cache[];
    int tid=threadIdx.x+blockIdx.x*blockDim.x, ci=threadIdx.x;
    double temp=0.0;
    while(tid<n){if(mask==nullptr||mask[tid]==0)temp+=a[tid]*b[tid];tid+=blockDim.x*gridDim.x;}
    cache[ci]=temp; __syncthreads();
    for(int i=blockDim.x/2;i!=0;i/=2){if(ci<i)cache[ci]+=cache[ci+i];__syncthreads();}
    if(ci==0)atomicAdd(result,cache[0]);
}

__global__ void update_p_kernel(double* p,const double* z,const int* mask,double beta,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    if(mask[idx]==0)p[idx]=z[idx]+beta*p[idx];else p[idx]=0.0;
}

// Fixed-coefficient Chebyshev search-direction update.
// p <- alpha*z + beta*p on free DOFs.
__global__ void chebyshev_direction_kernel(double* p,const double* z,const int* mask,double alpha,double beta,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    if(mask==nullptr||mask[idx]==0)p[idx]=alpha*z[idx]+beta*p[idx];else p[idx]=0.0;
}

// Generic masked vector operations used by restarted FGMRES.
// For solution updates the constrained entries of y are intentionally preserved.
__global__ void axpy_masked_kernel(double* y,const double* x,const int* mask,double alpha,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    if(mask==nullptr||mask[idx]==0)y[idx]+=alpha*x[idx];
}

// dst = alpha * src on free DOFs, dst = 0 on constrained DOFs.
__global__ void scaled_copy_masked_kernel(double* dst,const double* src,const int* mask,double alpha,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    dst[idx]=(mask==nullptr||mask[idx]==0)?alpha*src[idx]:0.0;
}

__global__ void init_r_z_p_block_kernel(double* r,double* z,double* p,const double* b,const double* diag,const int* mask,int num_nodes){
    int nid=blockIdx.x*blockDim.x+threadIdx.x;if(nid>=num_nodes)return;
    int i3=nid*3,i9=nid*9; double ri[3];
    for(int d=0;d<3;++d){if(mask[i3+d]==0){ri[d]=b[i3+d];r[i3+d]=ri[d];}else{ri[d]=0.0;r[i3+d]=0.0;}}
    double zi[3];
    zi[0]=diag[i9+0]*ri[0]+diag[i9+1]*ri[1]+diag[i9+2]*ri[2];
    zi[1]=diag[i9+3]*ri[0]+diag[i9+4]*ri[1]+diag[i9+5]*ri[2];
    zi[2]=diag[i9+6]*ri[0]+diag[i9+7]*ri[1]+diag[i9+8]*ri[2];
    for(int d=0;d<3;++d){if(mask[i3+d]==0){z[i3+d]=zi[d];p[i3+d]=zi[d];}else{z[i3+d]=0.0;p[i3+d]=0.0;}}
}

__global__ void update_x_r_z_block_kernel(double* x,double* r,double* z,const double* p,const double* Ap,const double* diag,const int* mask,double alpha,int num_nodes){
    int nid=blockIdx.x*blockDim.x+threadIdx.x;if(nid>=num_nodes)return;
    int i3=nid*3,i9=nid*9; double r_new[3];
    for(int d=0;d<3;++d){if(mask[i3+d]==0){x[i3+d]+=alpha*p[i3+d];r_new[d]=r[i3+d]-alpha*Ap[i3+d];r[i3+d]=r_new[d];}else r_new[d]=0.0;}
    double zi[3];
    zi[0]=diag[i9+0]*r_new[0]+diag[i9+1]*r_new[1]+diag[i9+2]*r_new[2];
    zi[1]=diag[i9+3]*r_new[0]+diag[i9+4]*r_new[1]+diag[i9+5]*r_new[2];
    zi[2]=diag[i9+6]*r_new[0]+diag[i9+7]*r_new[1]+diag[i9+8]*r_new[2];
    for(int d=0;d<3;++d)z[i3+d]=(mask[i3+d]==0)?zi[d]:0.0;
}

__global__ void compute_initial_residual_kernel(double* r,const double* b,const double* Ax,const int* bc_mask,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    r[idx]=(bc_mask[idx]==0)?b[idx]-Ax[idx]:0.0;
}

__global__ void apply_block_diag_kernel(double* dst,const double* src,const double* diag,const int* bc_mask,int num_nodes){
    int node_id=blockIdx.x*blockDim.x+threadIdx.x;if(node_id>=num_nodes)return;
    int b=node_id*3,o=node_id*9;
    double r0=bc_mask[b+0]?0.0:src[b+0],r1=bc_mask[b+1]?0.0:src[b+1],r2=bc_mask[b+2]?0.0:src[b+2];
    dst[b+0]=diag[o+0]*r0+diag[o+1]*r1+diag[o+2]*r2;
    dst[b+1]=diag[o+3]*r0+diag[o+4]*r1+diag[o+5]*r2;
    dst[b+2]=diag[o+6]*r0+diag[o+7]*r1+diag[o+8]*r2;
}


// ----------------------------------------------------------------
// 5. Generic Krylov update and experimental preconditioners
// ----------------------------------------------------------------
__global__ void update_x_r_kernel(
    double* x, double* r, const double* p, const double* Ap,
    const int* mask, double alpha, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (mask == nullptr || mask[idx] == 0) {
        x[idx] += alpha * p[idx];
        r[idx] -= alpha * Ap[idx];
    } else {
        r[idx] = 0.0;
    }
}

// Symmetrically weighted additive Schwarz:
//   M^-1 = sum_s (W R_s)^T A_s^-1 (W R_s)
// Each CUDA thread solves one dense local Cholesky system serially. This is an
// intentionally simple experimental implementation; it prioritizes numerical
// correctness and configurability over final GPU optimization.
__global__ void apply_schwarz_cholesky_kernel(
    double* dst,
    const double* src,
    const double* chol,
    const int* patch_start_node,
    const int* patch_node_count,
    const double* dof_weight,
    double* workspace,
    const int* bc_mask,
    int num_patches,
    int max_patch_dofs
) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_patches) return;

    const int start_node = patch_start_node[pid];
    const int nnode = patch_node_count[pid];
    const int n = nnode * 3;
    const size_t mat_base = (size_t)pid * (size_t)max_patch_dofs * (size_t)max_patch_dofs;
    const size_t work_base = (size_t)pid * (size_t)max_patch_dofs;

    // Forward solve L y = W R_s r.
    for (int i = 0; i < n; ++i) {
        int gdof = start_node * 3 + i;
        double rhs = (bc_mask[gdof] == 0) ? dof_weight[gdof] * src[gdof] : 0.0;
        for (int j = 0; j < i; ++j) {
            rhs -= chol[mat_base + (size_t)i * max_patch_dofs + j] * workspace[work_base + j];
        }
        double lii = chol[mat_base + (size_t)i * max_patch_dofs + i];
        workspace[work_base + i] = rhs / lii;
    }

    // Back solve L^T x = y, reusing workspace.
    for (int ii = n - 1; ii >= 0; --ii) {
        double rhs = workspace[work_base + ii];
        for (int j = ii + 1; j < n; ++j) {
            rhs -= chol[mat_base + (size_t)j * max_patch_dofs + ii] * workspace[work_base + j];
        }
        double lii = chol[mat_base + (size_t)ii * max_patch_dofs + ii];
        workspace[work_base + ii] = rhs / lii;
    }

    // Additive prolongation. Overlap requires atomic accumulation.
    for (int i = 0; i < n; ++i) {
        int gdof = start_node * 3 + i;
        if (bc_mask[gdof] == 0) {
            atomicAdd(&dst[gdof], dof_weight[gdof] * workspace[work_base + i]);
        }
    }
}

// One block per coarse basis vector. basis is basis-major [m][n].
__global__ void project_basis_kernel(
    const double* basis, const double* src, double* coeff, int m, int n
) {
    int k = blockIdx.x;
    if (k >= m) return;
    extern __shared__ double cache[];
    int tid = threadIdx.x;
    double sum = 0.0;
    const double* q = basis + (size_t)k * n;
    for (int i = tid; i < n; i += blockDim.x) sum += q[i] * src[i];
    cache[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) cache[tid] += cache[tid + stride];
        __syncthreads();
    }
    if (tid == 0) coeff[k] = cache[0];
}

__global__ void small_dense_matvec_kernel(
    const double* a, const double* x, double* y, int m
) {
    int i = threadIdx.x;
    if (i >= m) return;
    double sum = 0.0;
    for (int j = 0; j < m; ++j) sum += a[i * m + j] * x[j];
    y[i] = sum;
}

__global__ void add_basis_combination_kernel(
    double* dst, const double* basis, const double* alpha,
    const int* bc_mask, int m, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (bc_mask[idx] != 0) return;
    double sum = 0.0;
    for (int k = 0; k < m; ++k) sum += basis[(size_t)k * n + idx] * alpha[k];
    dst[idx] += sum;
}

extern "C" {
void launch_matrix_free_matvec_tet10(const double* d_nodes,const int* d_elements,const double* d_p,double* d_y,const int* d_bc_mask,int num_elements,double E,double nu,cudaStream_t stream){int threads=256,blocks=(num_elements+threads-1)/threads;matrix_free_matvec_tet10_kernel<<<blocks,threads,0,stream>>>(d_nodes,d_elements,d_p,d_y,d_bc_mask,num_elements,E,nu);}
void launch_compute_block_diag_tet10(const double* d_nodes,const int* d_elements,double* d_diag,int num_elements,double E,double nu,cudaStream_t stream){int threads=256,blocks=(num_elements+threads-1)/threads;compute_block_diag_tet10_kernel<<<blocks,threads,0,stream>>>(d_nodes,d_elements,d_diag,num_elements,E,nu);}
void launch_invert_block_diag(double* d_diag,const int* bc_mask,int num_nodes,cudaStream_t stream){int threads=256,blocks=(num_nodes+threads-1)/threads;invert_block_diag_kernel<<<blocks,threads,0,stream>>>(d_diag,bc_mask,num_nodes);}
void launch_dot_product(const double* d_a,const double* d_b,const int* d_mask,double* d_res,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;if(blocks>1024)blocks=1024;dot_product_kernel<<<blocks,threads,threads*sizeof(double),stream>>>(d_a,d_b,d_mask,d_res,n);}
void launch_update_p(double* d_p,const double* d_z,const int* d_mask,double beta,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;update_p_kernel<<<blocks,threads,0,stream>>>(d_p,d_z,d_mask,beta,n);}
void launch_chebyshev_direction(double* d_p,const double* d_z,const int* d_mask,double alpha,double beta,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;chebyshev_direction_kernel<<<blocks,threads,0,stream>>>(d_p,d_z,d_mask,alpha,beta,n);}
void launch_axpy_masked(double* d_y,const double* d_x,const int* d_mask,double alpha,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;axpy_masked_kernel<<<blocks,threads,0,stream>>>(d_y,d_x,d_mask,alpha,n);}
void launch_scaled_copy_masked(double* d_dst,const double* d_src,const int* d_mask,double alpha,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;scaled_copy_masked_kernel<<<blocks,threads,0,stream>>>(d_dst,d_src,d_mask,alpha,n);}
void launch_init_r_z_p_block(double* d_r,double* d_z,double* d_p,const double* d_b,const double* d_diag,const int* d_mask,int num_nodes,cudaStream_t stream){int threads=256,blocks=(num_nodes+threads-1)/threads;init_r_z_p_block_kernel<<<blocks,threads,0,stream>>>(d_r,d_z,d_p,d_b,d_diag,d_mask,num_nodes);}
void launch_update_x_r_z_block(double* d_x,double* d_r,double* d_z,const double* d_p,const double* d_Ap,const double* d_diag,const int* d_mask,double alpha,int num_nodes,cudaStream_t stream){int threads=256,blocks=(num_nodes+threads-1)/threads;update_x_r_z_block_kernel<<<blocks,threads,0,stream>>>(d_x,d_r,d_z,d_p,d_Ap,d_diag,d_mask,alpha,num_nodes);}
void launch_compute_initial_residual(double* r,const double* b,const double* Ax,const int* bc_mask,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;compute_initial_residual_kernel<<<blocks,threads,0,stream>>>(r,b,Ax,bc_mask,n);}
void launch_apply_block_diag(double* d_dst,const double* d_src,const double* d_diag,const int* d_bc_mask,int num_nodes,cudaStream_t stream){int threads=256,blocks=(num_nodes+threads-1)/threads;apply_block_diag_kernel<<<blocks,threads,0,stream>>>(d_dst,d_src,d_diag,d_bc_mask,num_nodes);}
void launch_update_x_r(double* x,double* r,const double* p,const double* Ap,const int* mask,double alpha,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;update_x_r_kernel<<<blocks,threads,0,stream>>>(x,r,p,Ap,mask,alpha,n);}
void launch_apply_schwarz_cholesky(double* dst,const double* src,const double* chol,const int* patch_start_node,const int* patch_node_count,const double* dof_weight,double* workspace,const int* bc_mask,int num_patches,int max_patch_dofs,cudaStream_t stream){int threads=128,blocks=(num_patches+threads-1)/threads;apply_schwarz_cholesky_kernel<<<blocks,threads,0,stream>>>(dst,src,chol,patch_start_node,patch_node_count,dof_weight,workspace,bc_mask,num_patches,max_patch_dofs);}
void launch_project_basis(const double* basis,const double* src,double* coeff,int m,int n,cudaStream_t stream){int threads=256;project_basis_kernel<<<m,threads,threads*sizeof(double),stream>>>(basis,src,coeff,m,n);}
void launch_small_dense_matvec(const double* a,const double* x,double* y,int m,cudaStream_t stream){int threads=32;if(m>32)threads=64;small_dense_matvec_kernel<<<1,threads,0,stream>>>(a,x,y,m);}
void launch_add_basis_combination(double* dst,const double* basis,const double* alpha,const int* bc_mask,int m,int n,cudaStream_t stream){int threads=256,blocks=(n+threads-1)/threads;add_basis_combination_kernel<<<blocks,threads,0,stream>>>(dst,basis,alpha,bc_mask,m,n);}
}
