// src/fem/rcm.rs
use std::time::Instant;

pub fn compute_bandwidth(elements: &[i32], nodes_per_elem: usize) -> i32 {
    let mut max_bw = 0;
    for elem in elements.chunks(nodes_per_elem) {
        let mut min_n = elem[0];
        let mut max_n = elem[0];
        for &n in elem {
            if n < min_n { min_n = n; }
            if n > max_n { max_n = n; }
        }
        let bw = max_n - min_n;
        if bw > max_bw { max_bw = bw; }
    }
    max_bw
}

pub fn apply_rcm(
    nodes: &[f64],
    elements: &[i32],
    fix_nodes: &[usize],
    load_nodes: &[usize],
    num_nodes: usize,
    nodes_per_elem: usize,
) -> (Vec<f64>, Vec<i32>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let start_time = Instant::now();

    let mut adj = vec![Vec::new(); num_nodes];
    for elem in elements.chunks(nodes_per_elem) {
        for i in 0..nodes_per_elem {
            for j in (i + 1)..nodes_per_elem {
                let n1 = elem[i] as usize;
                let n2 = elem[j] as usize;
                adj[n1].push(n2);
                adj[n2].push(n1);
            }
        }
    }

    for neighbors in &mut adj {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    let degrees: Vec<usize> = adj.iter().map(|n| n.len()).collect();

    let mut rcm_order = Vec::with_capacity(num_nodes);
    let mut visited = vec![false; num_nodes];

    for i in 0..num_nodes {
        if visited[i] { continue; }
        let mut start_node = i;
        let mut min_deg = usize::MAX;
        for j in i..num_nodes {
            if !visited[j] && degrees[j] < min_deg {
                min_deg = degrees[j];
                start_node = j;
            }
        }

        visited[start_node] = true;
        rcm_order.push(start_node);

        let mut head = rcm_order.len() - 1;
        while head < rcm_order.len() {
            let node = rcm_order[head];
            head += 1;
            let mut neighbors = adj[node].clone();
            neighbors.sort_by_key(|&n| degrees[n]);

            for n in neighbors {
                if !visited[n] {
                    visited[n] = true;
                    rcm_order.push(n);
                }
            }
        }
    }

    rcm_order.reverse();

    let mut old_to_new = vec![0; num_nodes];
    for (new_id, &old_id) in rcm_order.iter().enumerate() {
        old_to_new[old_id] = new_id;
    }

    let mut new_nodes = vec![0.0; num_nodes * 3];
    for new_id in 0..num_nodes {
        let old_id = rcm_order[new_id];
        new_nodes[new_id * 3 + 0] = nodes[old_id * 3 + 0];
        new_nodes[new_id * 3 + 1] = nodes[old_id * 3 + 1];
        new_nodes[new_id * 3 + 2] = nodes[old_id * 3 + 2];
    }

    let mut new_elements = vec![0; elements.len()];
    for i in 0..elements.len() {
        new_elements[i] = old_to_new[elements[i] as usize] as i32;
    }

    let mut new_fix_nodes = Vec::with_capacity(fix_nodes.len());
    for &old_id in fix_nodes { new_fix_nodes.push(old_to_new[old_id]); }

    let mut new_load_nodes = Vec::with_capacity(load_nodes.len());
    for &old_id in load_nodes { new_load_nodes.push(old_to_new[old_id]); }

    println!("  - RCM 処理完了: {:.3} 秒", start_time.elapsed().as_secs_f64());

    // old_to_new/new_to_old をそのまま返し、呼び出し側で O(N^2) の座標逆引きをしない。
    (new_nodes, new_elements, new_fix_nodes, new_load_nodes, old_to_new, rcm_order)
}
