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
            records: fit_rgba(o.width, o.height, &image, FitGuides::default())?,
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
fn focus_protects_detail_and_depth_separates_same_color_surfaces() -> Result<()> {
    // A low-contrast feature on one side of the frame. Focusing it must
    // preserve the surrounding pixels, including their non-opaque alpha.
    let mut rgba = [80, 100, 120, 174].repeat(16 * 8);
    rgba[4 * (2 * 16 + 3)] = 91;
    let mut mask = [0; 16 * 8];
    mask[2 * 16 + 3] = 255;
    let guides = FitGuides {
        focus: &mask,
        ..FitGuides::default()
    };
    let plain = fit_rgba(16, 8, &rgba, FitGuides::default())?;
    let focused = fit_rgba(16, 8, &rgba, guides)?;
    assert!(focused
        .chunks_exact(16)
        .any(|p| p[12..] == [91, 100, 120, 174]));
    assert_eq!(focused.last_chunk::<16>(), plain.last_chunk::<16>());
    assert_eq!(
        fit_rgba(
            16,
            8,
            &rgba,
            FitGuides {
                focus: &[0; 128],
                ..guides
            }
        )?,
        plain
    );

    // The depth edge cuts through an otherwise uniform tile. Project the
    // fitted centers back into the source camera and check each Z layer.
    let lens = [500., 430., 7., 5.];
    let mut z = [1200; 16 * 8];
    for row in z.chunks_exact_mut(16) {
        row[11..].fill(2400);
    }
    let scene = fit_scene(16, 8, &rgba, &z, lens, guides)?;
    let mut area = [0; 2];
    for p in scene.chunks_exact(32) {
        let value = |i| f32::from_le_bytes(p[i..i + 4].try_into().unwrap());
        let depth = value(8);
        let u = lens[2] + lens[0] * value(0) / depth;
        let size = (lens[0] * value(12) / (0.55 * depth)).round() as usize;
        let layer = usize::from(u >= 11.);
        assert!((depth - [1.2, 2.4][layer]).abs() < 0.001);
        assert_eq!(p[27], 174);
        area[layer] += size * size;
    }
    assert_eq!(area, [88, 40]);
    z[0] = 0;
    assert!(fit_scene(16, 8, &rgba, &z, lens, guides).is_err());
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

#[test]
fn projected_depth_tiles_preserve_words_and_reject_bad_lengths() -> Result<()> {
    let o = Options {
        width: 127,
        height: 93,
        ..Options::default()
    };
    let lens = [793.25, 843.75, 61.5, 48.25];
    let mut rgba = Vec::new();
    let mut z = Vec::new();
    for y in 0..o.height {
        for x in 0..o.width {
            let v = (x * 37 + y * 11) as u8;
            rgba.extend_from_slice(&[
                v,
                v.wrapping_add(60),
                v / 2,
                if x % 19 == 0 { 0 } else { 255 },
            ]);
            z.push((800 + x + y * 2) as u16);
        }
    }
    let mut frame = Drawing {
        timing: Timing {
            lens,
            ..Timing::default()
        },
        records: fit_scene(o.width, o.height, &rgba, &z, lens, FitGuides::default())?,
        cut: true,
    };
    // Force both forms through their inverse, independent of the size vote.
    let mut codec = ZstdCodec::new()?;
    let n = frame.records.len() / 32;
    let flat = projected::encode(&frame.records, lens, &mut codec)?;
    let mut tile = projected::tile(&flat, n, &o, &mut codec)?;
    let mut out = Vec::new();
    let mut surface = relief::Scratch::default();
    projected::decode_tiled(&tile, n, lens, &o, &mut codec, &mut surface, &mut out)?;
    assert_eq!(out, frame.records);
    tile[..4].fill(255);
    assert!(
        projected::decode_tiled(&tile, n, lens, &o, &mut codec, &mut surface, &mut out).is_err()
    );
    // A single, one-bit change in a late radius must survive any fallback.
    let last = frame.records.len() - 32;
    frame.records[last + 12] ^= 1;
    let file = encode_best(&o, core::slice::from_ref(&frame))?;
    assert_eq!(Decoder::new(&file)?.decode(0)?, frame.records);
    Ok(())
}
