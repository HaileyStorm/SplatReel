// Measure two independent streams. Start worker work first so both devices
// can make progress while JS waits for the GPU queue and mapped bytes.
import { openReel } from "./reel.mjs";
import { ReelGpu } from "./gpu.mjs";
import init, { ReelEncoder, ReelDecoder } from "./pkg/reel_wasm.js";

function same(a, b) {
    if (a.byteLength !== b.byteLength || a.some((v, i) => v !== b[i])) {
        throw new Error("Duplex data mismatch");
    }
}

export async function benchDuplex(source, playback, { gpu, workers = 4, passes = 5, mode = "cpu-encode" } = {}) {
    const cpuEncode = mode === "cpu-encode";
    if (!cpuEncode && mode !== "gpu-encode") throw new RangeError("Invalid duplex mode");
    if (!Number.isSafeInteger(passes) || passes <= 0 || !(passes % 2)) {
        throw new RangeError("Expected an odd positive pass count");
    }
    await init();
    const ownsGpu = !gpu;
    gpu ??= await ReelGpu.create();
    let pool, input, reader, encoder;
    try {
        input = new ReelDecoder(source);
        reader = new ReelDecoder(playback);
        pool = await openReel(cpuEncode ? undefined : playback, {workers});
        const settings = input.options();
        const [stride, width, height, fpsNum, fpsDen, group] = settings;
        const options = {stride, width, height, fpsNum, fpsDen, group};
        const rows = input.index(), lens = new Float32Array(rows.buffer, rows.byteOffset);
        const count = reader.index().length / 10;
        const into = cpuEncode ? new Uint8Array(reader.raw_bytes(0, count)) : undefined;
        const drawings = [];
        if (!cpuEncode) encoder = new ReelEncoder(...settings);
        for (let p = 0; p < rows.length; p += 10) {
            const records = input.decode(p / 10);
            const d = {frame: rows[p], hold: rows[p+1], cut: rows[p+3] === p / 10,
                lens: lens.slice(p+6, p+10), records};
            if (cpuEncode) drawings.push(d);
            else encoder.add(records, d.frame, d.hold, d.cut, d.lens);
        }
        const cpu = cpuEncode ? () => pool.encode(options, drawings) : () => pool.read();
        const device = cpuEncode ? () => gpu.decode(reader, 0, count, {into}) : () => gpu.encode(encoder);
        const run = async concurrent => {
            if (!concurrent) return [await cpu(), await device()];
            const pair = await Promise.allSettled([cpu(), device()]);
            for (const r of pair) if (r.status === "rejected") throw r.reason;
            return pair.map(r => r.value);
        };
        const expected = (await run(false))[cpuEncode ? 0 : 1];
        const ms = [[], []];
        for (let pass = 0; pass < passes; pass++) {
            for (const slot of [pass % 2, 1 - pass % 2]) {
                const start = performance.now();
                const pair = await run(slot === 1);
                ms[slot].push(+(performance.now() - start).toFixed(3));
                const file = pair[cpuEncode ? 0 : 1], frames = pair[cpuEncode ? 1 : 0];
                same(file, expected);
                if (frames.length !== count) throw new Error("Incorrect playback count");
                if (slot && pass === passes - 1) {
                    const check = new ReelDecoder(file);
                    try {
                        for (let i = 0; i < count; i++) same(frames[i], reader.decode(i));
                        for (let i = 0; i < rows.length / 10; i++) same(check.decode(i), input.decode(i));
                    } finally {
                        check.free();
                    }
                }
            }
        }
        return {mode, workers, passes, separateMs: ms[0], pairedMs: ms[1],
            encoded: expected.byteLength, ordered: gpu.last.ordered, fallback: gpu.last.fallback};
    } finally {
        pool?.close();
        input?.free();
        reader?.free();
        encoder?.free();
        if (ownsGpu) gpu.destroy();
    }
}
