//! Run explicitly on an authorized CUDA device. Read back the actual spans
//! handed to a renderer, including a key outside the requested range.
use splatreel_cuda::CudaCodec;
use sub_windsplat_core::{
    checksum, reel, Drawing, Options, Result, Timing, ENTRY_SIZE, HEADER_SIZE,
};

#[test]
#[ignore = "requires an NVIDIA device with NVRTC"]
fn checked_device_seek() -> Result<()> {
    let mut gpu = CudaCodec::new(0)?;
    for stride in [16, 32] {
        let options = Options {
            stride,
            ..Options::default()
        };
        let drawings: Vec<_> = [513, 511, 1, 257, 256, 255, 1025, 3]
            .into_iter()
            .enumerate()
            .map(|(i, count)| {
                let mut records = Vec::new();
                for j in 0..count {
                    for k in 0..stride as usize {
                        let byte = (j * 73 + k * 151) ^ (j >> 2);
                        records.push((byte + i) as u8);
                    }
                }
                Drawing {
                    records,
                    cut: i == 0,
                    timing: Timing {
                        frame: 7 + 2 * i as u32,
                        hold: 2,
                        lens: [-0., 1., 2., 3.],
                    },
                }
            })
            .collect();
        let mut file = gpu.encode(&options, &drawings)?;
        assert_eq!(file, reel::encode_ordered(&options, &drawings)?);
        let mut reader = reel::Decoder::new(&file)?;
        assert_eq!(reader.index()[1].key, 0);
        assert_eq!(reader.find(10)?, 1);
        let mut visited = 0;
        gpu.visit_device(&mut reader, 1..drawings.len(), |i, stream, view| {
            let actual = stream.clone_dtoh(&view).unwrap();
            stream.synchronize().unwrap();
            visited += 1;
            assert_eq!(i, visited);
            assert_eq!(actual, drawings[i].records);
            Ok(())
        })?;
        assert_eq!(visited, drawings.len() - 1);
        drop(reader);

        // Keep the packet and directory valid but make the reconstruction
        // checksum wrong. Do not deliver even the earlier valid drawing.
        file[HEADER_SIZE + ENTRY_SIZE + 32] ^= 1;
        file[36..40].fill(0);
        let crc = checksum(&file[..HEADER_SIZE + ENTRY_SIZE * drawings.len()]);
        file[36..40].copy_from_slice(&crc.to_le_bytes());
        let mut broken = reel::Decoder::new(&file)?;
        assert!(gpu
            .visit_device(&mut broken, 0..2, |_, _, _| panic!("unchecked buffer"))
            .is_err());
    }
    Ok(())
}
