use std::collections::VecDeque;

/// Return four-connected true regions that touch the image border.
pub fn border_connected(mask: &[bool], height: usize, width: usize) -> Vec<bool> {
    if height == 0 || width == 0 || mask.len() != height * width {
        return vec![false; height.saturating_mul(width)];
    }
    let mut pending = mask.to_vec();
    let mut connected = vec![false; height * width];
    let mut runs = VecDeque::new();

    for x in 0..width {
        visit_run(&mut pending, &mut connected, &mut runs, width, 0, x);
        visit_run(
            &mut pending,
            &mut connected,
            &mut runs,
            width,
            height - 1,
            x,
        );
    }
    for y in 0..height {
        visit_run(&mut pending, &mut connected, &mut runs, width, y, 0);
        visit_run(&mut pending, &mut connected, &mut runs, width, y, width - 1);
    }
    while let Some((y, left, right)) = runs.pop_front() {
        for neighbor in [y.checked_sub(1), Some(y + 1).filter(|next| *next < height)] {
            let Some(neighbor) = neighbor else {
                continue;
            };
            let mut x = left;
            while x < right {
                if pending[neighbor * width + x] {
                    visit_run(&mut pending, &mut connected, &mut runs, width, neighbor, x);
                }
                x += 1;
            }
        }
    }
    connected
}

fn visit_run(
    pending: &mut [bool],
    connected: &mut [bool],
    runs: &mut VecDeque<(usize, usize, usize)>,
    width: usize,
    y: usize,
    x: usize,
) {
    if !pending[y * width + x] {
        return;
    }
    let row_start = y * width;
    let mut left = x;
    while left > 0 && pending[row_start + left - 1] {
        left -= 1;
    }
    let mut right = x + 1;
    while right < width && pending[row_start + right] {
        right += 1;
    }
    for value in &mut pending[row_start + left..row_start + right] {
        *value = false;
    }
    for value in &mut connected[row_start + left..row_start + right] {
        *value = true;
    }
    runs.push_back((y, left, right));
}

#[cfg(test)]
mod tests {
    use super::border_connected;

    #[test]
    fn only_regions_attached_to_border_are_returned() {
        let mask = vec![
            false, true, false, false, false, //
            false, true, false, false, false, //
            false, false, true, false, false, //
            false, false, false, false, false, //
            false, false, false, false, false,
        ];
        let connected = border_connected(&mask, 5, 5);
        assert!(connected[1]);
        assert!(connected[6]);
        assert!(!connected[12]);
    }
}
