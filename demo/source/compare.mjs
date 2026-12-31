// Browser module. Benchmark the actual gallery rendering paths in memory,
// with one decode worker on CPU and completed GPU submissions on WebGPU.
import { openReel } from "../../web/reel.mjs";
import { scenes, makeScenePainter } from "../scenes.mjs";
import { createStage } from "../device.mjs";

export async function compare(id, passes = 3) {
    const bytes = new Uint8Array(await (await fetch(new URL("../assets/"+id+".sreel",import.meta.url))).arrayBuffer());
    const clip = await openReel(bytes);
    const {width} = scenes[id];
    const canvas = new OffscreenCanvas(width,width/2);
    const cpu = makeScenePainter(id,width);
    const pitch = Math.ceil(width * 4 / 256) * 256;
    let pixels, bgra;
    function capture(device, cmd, texture) {
        pixels ??= device.createBuffer({ size: pitch * width/2,
            usage:GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        bgra = texture.format === "bgra8unorm";
        cmd.copyTextureToBuffer({texture}, {buffer:pixels,bytesPerRow:pitch}, [width,width/2]);
    }
    const cpuFrame = async (i,mode,angle) =>
        cpu(await clip.decode(i),clip.options,clip.entry(i).lens,mode,angle);
    let gpu;
    try {
        const start = performance.now();
        gpu = await createStage(canvas,bytes,clip,id,width);
        const setupMs = performance.now()-start;
        const errors = [];
        for (const [i,mode,angle] of [[0,"render",0],[clip.length-1,"centers",0],
            [17,"depth", Math.min(12,scenes[id].turn)],[7,"render",-scenes[id].turn]]) {
            const a = await cpuFrame(i,mode,angle);
            await gpu.draw(i,mode,angle,undefined,capture);
            await pixels.mapAsync(GPUMapMode.READ);
            const b = new Uint8Array(pixels.getMappedRange());
            let abs = 0, squared = 0, light = 0;
            for (let j = 0; j < a.length; j += 3) {
                const k = Math.floor(j / (3*width))*pitch + (j/3 % width)*4;
                for (let c = 0; c < 3; c++) {
                    const diff = a[j+c]-b[k+(bgra ? 2-c : c)];
                    abs += Math.abs(diff);
                    squared += diff*diff;
                    light += b[k+c];
                }
            }
            pixels.unmap();
            if (!light) throw new Error(`Blank ${id} drawing ${i} (${mode})`);
            errors.push({i,mode,angle,mean:light/a.length,mae:abs/a.length,rmse:Math.sqrt(squared/a.length)});
        }
        const cpuMs = [], gpuMs = [];
        for (let p = 0; p < passes; ++p) {
            for (const isGpu of (p%2 ? [false,true] : [true,false])) {
                const t = performance.now();
                for (let i = 0; i < clip.length; i++) {
                    if (isGpu) await gpu.draw(i,"render",0);
                    else await cpuFrame(i,"render",0);
                }
                (isGpu ? gpuMs : cpuMs).push(performance.now()-t);
            }
        }
        return {id,adapter:gpu.adapter,frames:clip.length,setupMs,cpuMs,gpuMs,errors};
    } finally {
        pixels?.destroy();
        gpu?.close();
        clip.close();
    }
}
