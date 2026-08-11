// src/fem/msh_parser.rs
use mshio::mshfile::ElementType;
use std::collections::{HashMap, HashSet};

pub struct MeshData {
    pub nodes_flat: Vec<f64>,
    pub elements_flat: Vec<i32>,
    pub tag_to_index: HashMap<usize, usize>,
    pub num_nodes: usize,
    pub num_elements: usize,
    pub nodes_per_element: usize,
    /// Physical Group名 -> 所属する内部節点インデックスリスト のマップ
    pub physical_groups: HashMap<String, Vec<usize>>,
}

pub fn load_msh(file_path: &str) -> Result<MeshData, String> {
    let msh_bytes = std::fs::read(file_path).map_err(|e| e.to_string())?;
    let msh = mshio::parse_msh_bytes(&msh_bytes).map_err(|e| format!("{:?}", e))?;

    let mut nodes_flat = Vec::new();
    let mut tag_to_index = HashMap::new();
    let mut current_node_idx = 0;
    let mut global_implicit_tag = 1;

    // 1. 節点データの抽出
    if let Some(nodes_section) = &msh.data.nodes {
        for entity_block in &nodes_section.node_blocks {
            let coords = &entity_block.nodes;
            if let Some(tags) = &entity_block.node_tags {
                let mut sorted_tags: Vec<(&u64, &usize)> = tags.iter().collect();
                sorted_tags.sort_by_key(|k| *k.0);
                for (&tag, &coord_idx) in sorted_tags {
                    let tag_usize = tag as usize;
                    if !tag_to_index.contains_key(&tag_usize) {
                        tag_to_index.insert(tag_usize, current_node_idx);
                        current_node_idx += 1;
                        nodes_flat.push(coords[coord_idx].x);
                        nodes_flat.push(coords[coord_idx].y);
                        nodes_flat.push(coords[coord_idx].z);
                    }
                }
            } else {
                for node in coords {
                    let tag_usize = global_implicit_tag;
                    global_implicit_tag += 1;
                    if !tag_to_index.contains_key(&tag_usize) {
                        tag_to_index.insert(tag_usize, current_node_idx);
                        current_node_idx += 1;
                        nodes_flat.push(node.x);
                        nodes_flat.push(node.y);
                        nodes_flat.push(node.z);
                    }
                }
            }
        }
    } else {
        return Err("MSHファイルに節点データが含まれていません。".to_string());
    }
    let num_nodes = current_node_idx;

    // 2. Physical Names ($PhysicalNames) の解析
    // (dim, physical_tag) -> Name
    let mut ptag_to_name: HashMap<(i32, i32), String> = HashMap::new();
    let msh_str = String::from_utf8_lossy(&msh_bytes);
    let mut in_physical_names = false;

    for line in msh_str.lines() {
        let line = line.trim();
        if line == "$PhysicalNames" {
            in_physical_names = true;
            continue;
        }
        if line == "$EndPhysicalNames" {
            break;
        }
        if in_physical_names {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 {
                if let (Ok(dim), Ok(tag)) = (parts[0].parse::<i32>(), parts[1].parse::<i32>()) {
                    let name = parts[2..].join(" ").trim_matches('"').to_string();
                    ptag_to_name.insert((dim, tag), name);
                }
            }
        }
    }

    // 3. エンティティタグ (Surface/Curve/Point) -> Physical Group名リスト の対応付け
    // (dim, entity_tag) -> Vec<Name>
    let mut entity_to_names: HashMap<(i32, i32), Vec<String>> = HashMap::new();
    if let Some(entities) = &msh.data.entities {
        let register_entity =
            |dim: i32,
             entity_tag: i32,
             ptags: &[i32],
             map: &mut HashMap<(i32, i32), Vec<String>>| {
                let mut names = Vec::new();
                for &ptag in ptags {
                    if let Some(name) = ptag_to_name.get(&(dim, ptag)) {
                        names.push(name.clone());
                    }
                }
                if !names.is_empty() {
                    map.insert((dim, entity_tag), names);
                }
            };

        for s in &entities.surfaces {
            register_entity(2, s.tag, &s.physical_tags, &mut entity_to_names);
        }
        for c in &entities.curves {
            register_entity(
                1,
                c.tag,
                &s_tag_or_c(c.tag, &c.physical_tags),
                &mut entity_to_names,
            );
        }
        for p in &entities.points {
            register_entity(0, p.tag, &p.physical_tags, &mut entity_to_names);
        }
    }

    fn s_tag_or_c(_tag: i32, tags: &[i32]) -> &[i32] {
        tags
    }

    // 4. 要素の読み込みと Physical Group ごとの節点抽出
    let mut elements_flat = Vec::new();
    let mut num_elements = 0;
    let mut nodes_per_element = 0;
    let mut physical_group_gmsh_nodes: HashMap<String, HashSet<usize>> = HashMap::new();

    if let Some(elements_section) = &msh.data.elements {
        for entity_block in &elements_section.element_blocks {
            let key = (entity_block.entity_dim, entity_block.entity_tag);
            let p_names = entity_to_names.get(&key);

            // 境界要素（Surface/Curve/Point）に Physical Name が設定されている場合、節点を登録
            if let Some(names) = p_names {
                for element in &entity_block.elements {
                    for &node in &element.nodes {
                        for name in names {
                            physical_group_gmsh_nodes
                                .entry(name.clone())
                                .or_default()
                                .insert(node as usize);
                        }
                    }
                }
            }

            // Tet10 ソリッド要素のパース
            let target_n_nodes = match entity_block.element_type {
                ElementType::Tet10 => 10,
                _ => 0,
            };

            if target_n_nodes > 0 {
                if nodes_per_element == 0 {
                    nodes_per_element = target_n_nodes;
                }

                for element in &entity_block.elements {
                    num_elements += 1;
                    for &gmsh_node_tag in &element.nodes {
                        if let Some(&internal_idx) = tag_to_index.get(&(gmsh_node_tag as usize)) {
                            elements_flat.push(internal_idx as i32);
                        } else {
                            return Err(format!(
                                "要素節点タグ {} が見つかりません。",
                                gmsh_node_tag
                            ));
                        }
                    }
                }
            }
        }
    } else {
        return Err("MSHファイルに要素データが含まれていません。".to_string());
    }

    if num_elements == 0 {
        return Err("Tet10要素が見つかりませんでした。Mesh.ElementOrder = 2 に設定されているか確認してください。".to_string());
    }

    // 5. Gmsh 節点タグを内部インデックスリストに変換
    let mut physical_groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (name, gmsh_nodes) in physical_group_gmsh_nodes {
        let mut internal_nodes = Vec::new();
        for gmsh_node in gmsh_nodes {
            if let Some(&idx) = tag_to_index.get(&gmsh_node) {
                internal_nodes.push(idx);
            }
        }
        internal_nodes.sort_unstable();
        physical_groups.insert(name, internal_nodes);
    }

    Ok(MeshData {
        nodes_flat,
        elements_flat,
        tag_to_index,
        num_nodes,
        num_elements,
        nodes_per_element,
        physical_groups,
    })
}
