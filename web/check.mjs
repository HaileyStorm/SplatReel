// Run with "node web/check.mjs" after building Wasm. Exercise a worker
// boundary, a cut, holds and a reused camera and frame buffer in one stream.
import assert from "node:assert/strict";
import { openReel } from "./reel.mjs";

const pool = await openReel(undefined, { workers: 3 });
try {
    for (const [stride,profile] of [[16,"best"], [32,"best"]]) {
        const options = { stride, width: 256, height: 192, fpsNum: 24000, fpsDen: 1001, group: 3 };
        const length = stride * 1031;
        const records = Buffer.alloc(length+17, 0x71).subarray(11, 11+length);
        const lens = new Float32Array([0,-0,128,96]);
        const expected = [];
        async function* drawings() {
            for (let i = 0; i < 17; ++i) {
                lens[0] = i + 0.5;
                for (let j = 0; j < length; j += stride) {
                    records[j] = j/stride;
                    records[j+stride-1] = i;
                }
                const sample = { frame: i*2, hold: 2, cut: i === 4, records, lens };
                expected.push({ ...sample, records: new Uint8Array(records), lens: lens.slice() });
                yield sample;
            }
        }
        const bytes = await pool.encodeStream(options, drawings(), { profile, batchBytes: 7*length });
        assert.equal(records.byteLength, length);
        for (const profile of ["adaptive", "human", "ordered"]) {
            const alternative = await pool.encodeStream(options, expected, { profile, batchBytes: 7*length });
            assert(bytes.length <= alternative.length, `best exceeded ${profile} at stride ${stride}`);
        }
        const clip = await openReel(bytes, { workers: 2 });
        try {
            assert.deepEqual(clip.options, options);
            assert.equal(clip.length, expected.length);
            assert(clip.entry(4).cut);
            const frames = await clip.read();
            for (const [i,row] of expected.entries()) {
                assert.deepEqual(frames[i], row.records);
                assert.deepEqual(clip.entry(i).lens, row.lens);
                assert.equal(clip.find(row.frame+1), i);
            }
            assert.deepEqual(await Promise.all([9,0,16,1].map(i => clip.decode(i))),
                [9,0,16,1].map(i => expected[i].records));
        } finally {
            clip.close();
        }
        expected[7].frame++;
        await assert.rejects(pool.encodeStream(options, expected, { profile, batchBytes: 7*length }),
            /timeline/i);
    }
} finally {
    pool.close();
}
console.log("SplatReel worker round trips and timeline checks passed.");
