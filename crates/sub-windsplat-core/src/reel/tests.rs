use super::*;

#[test]
fn smallest_stream_preserves_registered_drawings_and_seeks() -> Result<()> {
    let o = Options {
        stride: 16,
        width: 80,
        height: 64,
        group: 5,
        ..Options::default()
    };
    let mut drawings = Vec::new();
    for i in 0..9u32 {
        let mut image = vec![255; (4 * o.width * o.height) as usize];
        for (j, pixel) in image.chunks_exact_mut(4).enumerate() {
            pixel[0] = (j as u32 / o.width * 13 + i / 2) as u8;
            pixel[1] = (j * 17) as u8;
        }
        drawings.push(Drawing {
            timing: Timing {
                frame: 100 + 2 * i,
                hold: 2,
                lens: [i as f32, -0., 40., 32.],
            },
            cut: i == 3,
            records: fit_rgba(o.width, o.height, &image, &[], &[])?,
        });
    }
    assert!(!learn_field(&o, &drawings)?.is_empty());
    let bytes = encode_best(&o, &drawings)?;
    for writer in [encode, encode_ordered, encode_human] {
        assert!(bytes.len() <= writer(&o, &drawings)?.len());
    }
    let mut reader = Decoder::new(&bytes)?;
    assert_eq!(reader.index()[3].key, 3);
    for (i, drawing) in drawings.iter().enumerate().rev() {
        let timing = reader.index()[i].timing;
        assert_eq!(
            timing.lens.map(f32::to_bits),
            drawing.timing.lens.map(f32::to_bits)
        );
        assert_eq!(reader.find(drawing.timing.frame + 1)?, i);
        assert_eq!(reader.decode(i)?, drawing.records);
    }
    Ok(())
}

#[test]
fn portrait_preserves_invisible_drawings_with_an_opaque_reference() -> Result<()> {
    let mut point = [0; 32];
    for offset in [8, 12, 16, 20] {
        point[offset..offset + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    point[27] = 255;
    let blank = fit_portrait(
        8,
        8,
        &[0; 8 * 8 * 4],
        &point.repeat(729),
        [10., 10., 4., 4.],
    )?;
    assert_eq!(blank.len(), 32);
    assert_eq!(blank[27], 0);
    Ok(())
}
