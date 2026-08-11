// src/fem/vtk_export.rs
use std::path::Path;
use vtkio::model::{
    Attribute, Attributes, ByteOrder, CellType, Cells, DataArray, DataSet, ElementType, IOBuffer,
    Piece, UnstructuredGridPiece, Version, VertexNumbers, Vtk,
};

pub fn element_to_node_scalars(
    elem_data: &[f64],
    elements: &[i32],
    nodes_per_elem: usize,
    num_nodes: usize,
    num_elements: usize,
) -> Vec<f64> {
    let mut node_sums = vec![0.0f64; num_nodes];
    let mut node_counts = vec![0usize; num_nodes];

    for e in 0..num_elements {
        let val = if elem_data[e].is_nan() || elem_data[e].is_infinite() { 0.0 } else { elem_data[e] };
        for n in 0..nodes_per_elem {
            let node_id = elements[e * nodes_per_elem + n] as usize;
            if node_id < num_nodes {
                node_sums[node_id] += val;
                node_counts[node_id] += 1;
            }
        }
    }

    let mut node_data = vec![0.0f64; num_nodes];
    for i in 0..num_nodes {
        if node_counts[i] > 0 {
            let v = node_sums[i] / (node_counts[i] as f64);
            node_data[i] = if v.is_nan() || v.is_infinite() { 0.0 } else { v };
        }
    }
    node_data
}

pub fn export_vtu_advanced(
    file_path: &str,
    nodes: &[f64],
    elements: &[i32],
    nodes_per_elem: usize,
    displacements: &[f64],
    von_mises_input: &[f64],
    num_nodes: usize,
    num_elements: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let vm_nodes = element_to_node_scalars(von_mises_input, elements, nodes_per_elem, num_nodes, num_elements);

    let cell_type = CellType::QuadraticTetra;
    let mut connectivity: Vec<u64> = Vec::with_capacity(num_elements * nodes_per_elem);
    let mut cell_types = Vec::with_capacity(num_elements);

    for e in 0..num_elements {
        cell_types.push(cell_type.clone());
        let base = e * nodes_per_elem;
        // Gmsh Tet10 and VTK_QUADRATIC_TETRA differ in the final two edge nodes.
        // Gmsh : (0-1),(1-2),(2-0),(0-3),(2-3),(1-3)
        // VTK   : (0-1),(1-2),(2-0),(0-3),(1-3),(2-3)
        // Therefore convert [0,1,2,3,4,5,6,7,8,9] -> [0,1,2,3,4,5,6,7,9,8].
        const GMSH_TO_VTK_TET10: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8];
        for &i in &GMSH_TO_VTK_TET10 {
            connectivity.push(elements[base + i] as u64);
        }
    }

    let offsets: Vec<u64> = (1..=num_elements).map(|e| (e * nodes_per_elem) as u64).collect();

    let point_attributes = Attributes {
        point: vec![
            Attribute::DataArray(DataArray {
                name: "Displacement".to_string(),
                elem: ElementType::Generic(3),
                data: IOBuffer::F64(displacements.to_vec()),
            }),
            Attribute::DataArray(DataArray {
                name: "VonMisesStress".to_string(),
                elem: ElementType::Scalars { num_comp: 1, lookup_table: None },
                data: IOBuffer::F64(vm_nodes),
            }),
        ],
        cell: vec![],
    };

    let grid_piece = UnstructuredGridPiece {
        points: IOBuffer::F64(nodes.to_vec()),
        cells: Cells {
            cell_verts: VertexNumbers::XML { connectivity, offsets },
            types: cell_types,
        },
        data: point_attributes,
    };

    let vtk_file = Vtk {
        version: Version::new(),
        title: "mf_solver FEM Simulation Results".to_string(),
        byte_order: ByteOrder::LittleEndian,
        file_path: None,
        data: DataSet::UnstructuredGrid {
            meta: None,
            pieces: vec![Piece::Inline(Box::new(grid_piece))],
        },
    };

    vtk_file.export(Path::new(file_path))?;
    Ok(())
}
