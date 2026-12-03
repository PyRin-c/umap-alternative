//! Label propagation on the coarse levels of umap-learn 0.6's recursive
//! initialization.
//!
//! Below the top level, a part joins the neighbor label holding the most edge
//! weight once that weight exceeds a share of the part's total, and parts the
//! propagation leaves unlabeled take the first labeled vertex a search of
//! their neighborhood reaches.

use crate::rng::sample_vertex;

/// Propagate `labels` (negative for unlabeled) over a CSR graph with the
/// share rule, then label the remaining outliers from `seed`.
///
/// Each sweep reads the previous sweep's labels. Every fifth sweep, starting
/// with the first, stops the propagation when no row is unlabeled or when the
/// unlabeled count has not changed since the previous check.
pub fn share_label_propagation(
    indptr: &[usize],
    indices: &[usize],
    weights: &[f32],
    labels: &mut Vec<i64>,
    share: f64,
    max_sweeps: usize,
    seed: [i64; 3],
) {
    let unlabeled = |labels: &[i64]| labels.iter().filter(|&&label| label < 0).count();
    let mut previous = unlabeled(labels);
    let mut current = previous;
    let mut votes: Vec<(i64, f32)> = Vec::new();
    for sweep in 0..max_sweeps {
        let mut next = labels.clone();
        for (row, label) in next.iter_mut().enumerate() {
            if labels[row] >= 0 {
                continue;
            }
            votes.clear();
            let mut total = 0.0_f64;
            for edge in indptr[row]..indptr[row + 1] {
                let neighbor_label = labels[indices[edge]];
                let weight = weights[edge];
                total += f64::from(weight);
                match votes.iter_mut().find(|(seen, _)| *seen == neighbor_label) {
                    Some((_, vote)) => *vote += weight,
                    None => votes.push((neighbor_label, weight)),
                }
            }
            // Ties go to the later label in first-vote order.
            let mut best = share * total;
            for &(candidate, vote) in &votes {
                if candidate == -1 {
                    continue;
                }
                let vote = f64::from(vote);
                if vote > best {
                    best = vote;
                    *label = candidate;
                } else if vote == best {
                    *label = candidate;
                }
            }
        }
        *labels = next;
        if sweep % 5 == 0 {
            current = unlabeled(labels);
            if current == 0 || current == previous {
                break;
            }
        }
        previous = current;
    }
    label_outliers(indptr, indices, labels, seed);
}

/// Give each unlabeled row the label of the first labeled vertex reached by a
/// last-in, first-out search of at most 100 expansions, or else a label drawn
/// from `seed` offset by the row.
pub fn label_outliers(indptr: &[usize], indices: &[usize], labels: &mut [i64], seed: [i64; 3]) {
    let n_labels = (labels.iter().copied().max().unwrap_or(-1) + 1).max(1) as usize;
    let mut queue = Vec::new();
    for row in 0..labels.len() {
        if labels[row] >= 0 {
            continue;
        }
        queue.clear();
        queue.push(row);
        let mut expansions = 0;
        let mut found = None;
        while found.is_none() && expansions < 100 {
            let Some(current) = queue.pop() else {
                break;
            };
            expansions += 1;
            for &neighbor in &indices[indptr[current]..indptr[current + 1]] {
                if labels[neighbor] >= 0 {
                    found = Some(labels[neighbor]);
                    break;
                }
                queue.push(neighbor);
            }
        }
        labels[row] = match found {
            Some(label) => label,
            None => {
                let mut lanes = seed.map(|lane| lane.wrapping_add(row as i64));
                sample_vertex(&mut lanes, n_labels) as i64
            }
        };
    }
}
