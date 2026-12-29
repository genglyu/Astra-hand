//! Host-only functional comparison. Read a sequence of 12 little-endian floats.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    assert_eq!(input.len() % 48, 0);
    let mut out = io::BufWriter::new(io::stdout().lock());
    out.write_all(&(picker::DATA_BYTES as u32).to_le_bytes())?;
    for block in input.chunks_exact(48) {
        let mut x = [0f32; 12];
        for (v, chunk) in x.iter_mut().zip(block.chunks_exact(4)) {
            *v = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        match picker::choose(&x) {
            Some(c) => {
                let early = picker::choose_from_reply(&[x[1], x[2], x[3], x[7], x[8], x[9]]);
                assert_eq!(Some(c), early);
                out.write_all(&[c.preparation, c.strike])?;
                out.write_all(&c.shift_urad.to_le_bytes())?;
                for a in c.amplitudes_urad {
                    out.write_all(&a.to_le_bytes())?;
                }
            }
            None => out.write_all(&[255; 64])?,
        }
    }
    out.flush()
}
