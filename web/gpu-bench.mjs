// Browser acceptance and timing. Input preparation and reference comparisons
// are outside the timed codec operations. Supply a GPU to reuse its pipelines.
import init, { ReelDecoder, ReelEncoder } from "./pkg/reel_wasm.js";
import { ReelGpu } from "./gpu.mjs";

function same(actual, expected, label) {
    if (actual.length !== expected.length) throw new Error(label + " length mismatch");
    for (let i = 0; i < actual.length; i++) {
        if (actual[i] !== expected[i]) throw new Error(label + " mismatch at " + i);
    }
}

const round = ms => +ms.toFixed(3);
const median = xs => [...xs].sort((x, y) => x - y)[xs.length >> 1];
function summarize(samples) {
    return Object.fromEntries(Object.keys(samples[0]).map(key => {
        const values = samples.map(s => s[key]);
        return [key, values.includes(null) ? null : round(median(values))];
    }));
}

export async function bench(source, { passes = 5, gpu, reuse = false, cuts } = {}) {
    if (!Number.isSafeInteger(passes) || passes <= 0 || !(passes % 2)) {
        throw new RangeError("Expected an odd positive pass count");
    }
    const start = performance.now();
    await init();
    const wasmSetupMs = round(performance.now() - start);
    const ownsGpu = !gpu;
    gpu ??= await ReelGpu.create();
    let reference, encoder, check;
    try {
        reference = new ReelDecoder(source);
        const options = reference.options(), rows = reference.index(), count = rows.length / 10;
        const lens = new Float32Array(rows.buffer, rows.byteOffset, rows.length);
        // Optional original input keys let the CUDA and WebGPU benchmarks
        // use the same cuts even after an adaptive encode selected more keys.
        if (cuts != null && (cuts.length !== count || !cuts.every(x => x === 0 || x === 1))) {
            throw new RangeError("Expected one cut bit per drawing");
        }
        const cut = i => cuts == null ? rows[i * 10 + 3] === i : !!cuts[i];
        encoder = new ReelEncoder(...options);
        let raw = 0;
        for (let i = 0; i < count; i++) {
            const p = i * 10, records = reference.decode(i);
            raw += records.length;
            encoder.add(records, rows[p], rows[p + 1], cut(i), lens.subarray(p + 6, p + 10));
        }

        const into = reuse ? new Uint8Array(raw) : undefined;
        const forward = [], inverse = [], resident = [], cpu = [];
        let file, frames;
        // Pass zero populates GPU allocations, browser caches and Wasm memory.
        for (let pass = 0; pass <= passes; pass++) {
            file = await gpu.encode(encoder);
            if (pass) forward.push(gpu.last);
            check?.free();
            check = undefined;
            check = new ReelDecoder(file);
            frames = await gpu.decode(check, 0, count, { into });
            if (pass) inverse.push(gpu.last);
            await gpu.visitDevice(check, 0, count, () => {});
            if (pass) resident.push(gpu.last);
            const t = performance.now();
            for (let i = 0; i < count; i++) check.decode(i);
            if (pass) cpu.push(performance.now() - t);
        }

        same(check.options(), options, "Options");
        const next = check.index();
        if (next.length !== rows.length || frames.length !== count) throw new Error("Drawing count changed");
        let seek = count - 1;
        for (let i = count - 1; i >= 0; i--) {
            const p = i * 10;
            if ((cut(i) && next[p + 3] !== i) ||
                check.find(rows[p]) !== i || check.find(rows[p] + rows[p + 1] - 1) !== i) {
                throw new Error("Cut or hold mismatch at " + i);
            }
            if (next[p + 3] !== i) seek = i;
            same(next.subarray(p, p + 3), rows.subarray(p, p + 3), "Timeline");
            same(next.subarray(p + 6, p + 10), rows.subarray(p + 6, p + 10), "Camera bits");
            const original = reference.decode(i);
            same(check.decode(i), original, "CPU drawing " + i);
            same(frames[i], original, "GPU drawing " + i);
        }
        const expected = reference.decode(seek);
        const slot = into?.subarray(0, expected.length);
        const [single] = await gpu.decode(check, seek, seek + 1, { into: slot });
        if (slot && (single.buffer !== slot.buffer || single.byteOffset !== slot.byteOffset)) {
            throw new Error("GPU seek did not use the supplied storage");
        }
        same(single, expected, "GPU seek");
        // Read back the selected device slice independently of the usual
        // host path. The actual renderer doesn't pay for this extra copy.
        await gpu.visitDevice(check, seek, seek+1, async (buffer, first, spans, device) => {
            if (first !== seek || spans.length !== 1) throw new Error("GPU seek span");
            const [{offset,size}] = spans;
            const copy = device.createBuffer({size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
            try {
                const cmd = device.createCommandEncoder();
                cmd.copyBufferToBuffer(buffer,offset,copy,0,size);
                device.queue.submit([cmd.finish()]);
                await copy.mapAsync(GPUMapMode.READ);
                same(new Uint8Array(copy.getMappedRange()), expected, "Resident GPU seek");
            } finally {
                copy.destroy();
            }
        });
        return { file, results: {
            adapter: gpu.adapterInfo, gpuSetupMs: round(gpu.setupMs), wasmSetupMs, passes, reuse,
            drawings: count, raw, input: source.byteLength, stored: file.byteLength,
            encodeMBps: round(raw / median(forward.map(s => s.totalMs)) / 1000),
            readMBps: round(raw / median(inverse.map(s => s.totalMs)) / 1000),
            encodeMs: forward.map(s => round(s.totalMs)), readMs: inverse.map(s => round(s.totalMs)),
            cpuReadMs: cpu.map(round), forward: summarize(forward), inverse: summarize(inverse),
            resident: summarize(resident), residentMs: resident.map(s => round(s.totalMs)),
        } };
    } finally {
        reference?.free();
        encoder?.free();
        check?.free();
        if (ownsGpu) gpu.destroy();
    }
}
