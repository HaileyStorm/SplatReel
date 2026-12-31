// Render RGB and a known soft foreground mask from the same drawing.
// Run with a fresh destination. No computer vision model is involved.
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { openReel } from "../web/reel.mjs";
import { makePainter } from "../web/paint.mjs";

const [out] = process.argv.slice(2);
if (!out) throw new Error("Usage: node bench/koi_labels.mjs NEW_DIRECTORY");
await mkdir(out);
for (const name of ["photos", "truth"]) await mkdir(join(out,name));
const source = await openReel(await readFile(new URL("../demo/assets/koi.sreel",import.meta.url)));
try {
    const {width,height} = source.options;
    const image = makePainter(width,height), mask = makePainter(width,height);
    const plane = new Uint8Array(width*height);
    for (let i=0;i<source.length;++i) {
        const records = await source.decode(i), stem = String(i).padStart(4,"0");
        const args = [source.options,source.entry(i).lens,"paint"];
        const save = (name,magic,bytes) => writeFile(join(out,name),
            Buffer.concat([Buffer.from(`${magic}\n${width} ${height}\n255\n`),Buffer.from(bytes)]));
        await save("photos/"+stem+".ppm","P6",image(records,...args));
        const colors = new Uint8Array(records);
        for (let p=0;p<colors.length;p+=16) {
            // Fish 3 in demo/source/koi.py has Z=34000, fins up to
            // 34400 and a detached shadow at 34900. Keep every alpha.
            const z = colors[p+4]+colors[p+5]*256;
            colors.fill(z>33000 && z<=34400 ? 255 : 0,p+12,p+15);
        }
        const coverage=mask(colors,...args);
        for (let k=0;k<plane.length;++k) plane[k]=coverage[3*k];
        await save("truth/"+stem+".pgm","P5",plane);
    }
} finally {
    source.close();
}
