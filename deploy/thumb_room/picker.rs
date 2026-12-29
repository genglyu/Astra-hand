//! Pure local choice, no allocator, time source, contact inference or actuator access.
//! Build with THUMB_ROOM_TABLE set to the absolute path of the generated table.
#![no_std]
#![forbid(unsafe_code)]

mod data {
    include!(env!("THUMB_ROOM_TABLE"));
}

/// This only counts the typed arrays. It excludes the code, alignment, task,
/// shared camera and servo, motion generator and safety checks.
pub const DATA_BYTES: usize = core::mem::size_of_val(&data::ROOT)
    + core::mem::size_of_val(&data::SPLIT)
    + core::mem::size_of_val(&data::CUT)
    + core::mem::size_of_val(&data::LUT)
    + core::mem::size_of_val(&data::MINIMUM)
    + core::mem::size_of_val(&data::THUMB)
    + core::mem::size_of_val(&data::FINGER);

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Choice {
    pub preparation: u8,
    pub strike: u8,
    pub amplitudes_urad: [i32; 15],
    pub shift_urad: i16,
}

/// Wait (ms), three early loads and three recent loads (N), four image
/// measurements, previous advice. Unknowns must not silently become zero.
pub fn choose(input: &[f32; 12]) -> Option<Choice> {
    if !input.iter().all(|v| v.is_finite()) {
        return None;
    }
    choose_from_reply(&[input[1], input[2], input[3], input[7], input[8], input[9]])
}

/// Only the three early pad loads, two pixel coordinates and the image angle.
/// A suggestion has no authority to change a command or skip a later check.
pub fn choose_from_reply(input: &[f32; 6]) -> Option<Choice> {
    if !input.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut row = 0usize;
    for [root, start, stride] in data::ROOT {
        let mut node = root as usize;
        for _ in 0..3 {
            if node >= 128 {
                break;
            }
            let [column, left, right] = *data::SPLIT.get(node)?;
            let cut = f32::from_bits(*data::CUT.get(node)?);
            node = if *input.get(column as usize)? <= cut {
                left as usize
            } else {
                right as usize
            };
        }
        let leaf = node.checked_sub(128)?;
        if leaf >= stride as usize {
            return None;
        }
        row = *data::LUT.get(start as usize + row * stride as usize + leaf)? as usize;
        if row < 35 {
            let prep = row / 7;
            let strike = row % 7;
            let amplitudes_urad = if prep == 0 {
                [0; 15]
            } else {
                data::THUMB
                    .get(prep - 1)?
                    .map(|v| data::MINIMUM[0] + i32::from(v))
            };
            return Some(Choice {
                preparation: prep as u8 + 1,
                strike: strike as u8,
                amplitudes_urad,
                shift_urad: *data::FINGER.get(strike)?,
            });
        }
        row -= 35;
    }
    None
}
