// End-to-end driver for the shipped pool. Browser use: import { measure }
// and pass a clip's Uint8Array, the worker count and an odd number of passes.
import { openReel } from "./reel.mjs";

function median(samples) {
    const sorted = [...samples].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
}

function assertEqual(bytes, expected, i) {
    if (bytes.length !== expected.length) throw new Error(`Wrong length at ${i}`);
    for (let j = 0; j < bytes.length; j++) {
        if (bytes[j] !== expected[j]) throw new Error(`Drawing ${i} differs at byte ${j}`);
    }
}

export async function measure(source, workers, passes = 5, { webgpu = false, profile = "adaptive" } = {}) {
    if (!Number.isSafeInteger(passes) || passes <= 0 || !(passes % 2)) {
        throw new Error("Expected an odd positive pass count");
    }
    const start = performance.now();
    const pool = await openReel(source, { workers, webgpu });
    const openMs = performance.now() - start;
    let drawings, options, file;
    const read = [], encode = [];
    try {
        options = pool.options;
        // One unmeasured pass for compilation and buffer growth. A self-key
        // becomes a required cut, matching native unpack then pack semantics.
        drawings = (await pool.read()).map((records, i) => ({ ...pool.entry(i), records }));
        file = await pool.encode(options, drawings, { profile });
        for (let pass = 0; pass < passes; pass++) {
            let t = performance.now();
            await pool.read();
            read.push(performance.now() - t);
            t = performance.now();
            file = await pool.encode(options, drawings, { profile });
            encode.push(performance.now() - t);
        }
    } finally {
        pool.close();
    }

    // Reopen the newly encoded file. Use one worker so every group boundary
    // and out-of-order anchor must also work outside the original pool.
    const check = await openReel(file);
    try {
        if (check.length !== drawings.length || Object.keys(options).some(k => check.options[k] !== options[k])) {
            throw new Error("Stream options or length changed");
        }
        const order = drawings.map((_, i) => i);
        let seed = 74;
        for (let i = order.length - 1; i > 0; --i) {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            const j = seed % (i + 1);
            [order[i], order[j]] = [order[j], order[i]];
        }
        for (const i of order) {
            const a = drawings[i], b = check.entry(i);
            if (a.frame !== b.frame || a.hold !== b.hold || (a.cut && !b.cut) ||
                a.lens.some((x, k) => !Object.is(x, b.lens[k])) ||
                check.find(a.frame) !== i || check.find(a.frame + a.hold - 1) !== i) {
                throw new Error(`Timeline or camera changed at ${i}`);
            }
            assertEqual(await check.decode(i), a.records, i);
        }
    } finally {
        check.close();
    }
    const raw = drawings.reduce((n, d) => n + d.records.byteLength, 0);
    const round = n => +n.toFixed(3);
    return {
        file, results: {
            workers, passes, profile, ...(webgpu && { devices: pool.devices, gpuStats: pool.gpuStats }), drawings: drawings.length, raw,
            input: source.byteLength, stored: file.length, openMs: round(openMs),
            encodeMBps: round(raw / median(encode) / 1000),
            readMBps: round(raw / median(read) / 1000),
            encodeMs: encode.map(round), readMs: read.map(round),
        },
    };
}

if (typeof process !== "undefined" && process.versions?.node && import.meta.main) {
    const { readFile, writeFile } = await import("node:fs/promises");
    const { join, basename } = await import("node:path");
    const [, , sizes, passes, ...paths] = process.argv;
    if (!paths.length) throw new Error("node web/bench.mjs 1,4 5 CLIP.sreel [...]");
    for (const path of paths) {
        const source = await readFile(path);
        for (const workers of sizes.split(",").map(Number)) {
            const { file, results } = await measure(source, workers, Number(passes));
            console.log(JSON.stringify({ path, ...results }));
            if (process.env.REEL_BENCH_OUT) {
                const out = join(process.env.REEL_BENCH_OUT, `${workers}-${basename(path)}`);
                await writeFile(out, file, { flag: "wx" });
            }
        }
    }
}
