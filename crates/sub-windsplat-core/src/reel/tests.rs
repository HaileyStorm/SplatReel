use super::*;

#[test]
fn device_tile_checksums_cover_full_and_partial_drawings() -> Result<()> {
    // A CPU-only build can check both device tile sizes against complete
    // drawings without emulating the predictor or depending on a GPU.
    for stride in [16, 32] {
        let options = Options {
            stride,
            ..Options::default()
        };
        let drawings: Vec<_> = [1024, 1537]
            .into_iter()
            .enumerate()
            .map(|(frame, n)| Drawing {
                timing: Timing {
                    frame: frame as u32,
                    ..Timing::default()
                },
                cut: true,
                records: (0..n * stride)
                    .map(|i| (i ^ (i >> 6) ^ (i >> 11)) as u8)
                    .collect(),
            })
            .collect();
        let file = encode_ordered(&options, &drawings)?;
        let mut reader = Decoder::new(&file)?;
        let batch = device::Batch::decode(&mut reader, 0..drawings.len())?;
        for records in [256, 512] {
            let mut sums: Vec<_> = drawings
                .iter()
                .flat_map(|d| d.records.chunks(records * stride as usize).map(checksum))
                .collect();
            assert_eq!(batch.verify_tiles(&sums, records)?, 0);
            sums[1] ^= 1;
            assert!(batch.verify_tiles(&sums, records).is_err());
        }
    }
    Ok(())
}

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

#[test]
fn mixed_static_and_projected_regions_survive_seek_and_reject_nesting() -> Result<()> {
    let o = Options {
        width: 64,
        height: 64,
        ..Options::default()
    };
    let lens = [128., 128., 32., 32.];
    let mut point = [0; 32];
    for offset in [8, 12, 16, 20] {
        point[offset..offset + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    point[27] = 255;
    let mut rgba = vec![255; 64 * 64 * 4];
    let mut noise = 29171u32;
    let mut random = || {
        noise ^= noise << 13;
        noise ^= noise >> 17;
        noise ^= noise << 5;
        noise as u8
    };
    for p in rgba.chunks_exact_mut(4) {
        p[0] = random();
        p[1] = random();
    }
    let cells = fit_portrait(64, 64, &rgba, &point.repeat(729), lens)?;
    let mut anchor = Drawing {
        timing: Timing {
            lens,
            ..Timing::default()
        },
        records: (0..1024 * 32).map(|_| random()).collect(),
        cut: true,
    };
    let mut moved = anchor.clone();
    anchor.records.extend((0..cells.len()).map(|_| random()));
    moved.records.extend_from_slice(&cells);
    moved.cut = false;
    moved.timing.frame = 1;
    let frames = [anchor, moved];
    let mut data = encode_best(&o, &frames)?;
    let mut reader = Decoder::new(&data)?;
    assert_eq!(reader.decode(1)?, frames[1].records);
    assert_eq!(reader.decode(0)?, frames[0].records);
    let mut toc = reader.index().to_vec();
    let entry = &mut toc[1];
    assert_eq!(entry.coding, REGIONS);
    let start = entry.offset as usize;
    // A nested region is invalid even with matching outer checksums.
    data[start + 8] = REGIONS as u8;
    entry.packet_crc = checksum(&data[start..]);
    finish(&o, &toc, 0, &mut data);
    assert!(Decoder::new(&data)?.decode(1).is_err());
    Ok(())
}
