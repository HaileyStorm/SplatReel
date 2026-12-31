// Run after web/build.sh. There is no source-media or generator input to
// this exporter. The MP4 and poster come from the checked .sreel drawings.
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { once } from "node:events";
import { openReel } from "../../web/reel.mjs";
import { scenes, makeScenePainter } from "../scenes.mjs";

const [directory = "demo/assets", ...requested] = process.argv.slice(2);
for (const id of requested.length ? requested : Object.keys(scenes)) {
    const { width, poster } = scenes[id];
    const base = join(directory, id);
    const clip = await openReel(await readFile(base + ".sreel"));
    try {
        const { fpsNum, fpsDen } = clip.options;
        const render = makeScenePainter(id, width);
        const input = ["-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", `${width}x${width/2}`, "-r", `${fpsNum}/${fpsDen}`, "-i", "pipe:0", "-an"];
        const movie = spawn("ffmpeg", [...input, "-c:v", "libx264", "-threads", "3", "-crf", "15",
            "-pix_fmt", "yuv420p", "-preset", "slow", "-movflags", "+faststart", base + ".mp4"],
            { stdio: ["pipe", "inherit", "inherit"] });
        const closed = once(movie, "close");
        let writeError, frames = 0;
        movie.stdin.on("error", error => { writeError = error; });
        try {
            for (let i = 0; i < clip.length; ++i) {
                const row = clip.entry(i);
                const records = await clip.decode(i);
                // Snapshot the reusable painting buffer before queuing it.
                const frame = Buffer.from(render(records, clip.options, row.lens, "render", 0));
                if (i === poster) {
                    const still = spawnSync("ffmpeg", [...input, "-frames:v", "1", "-c:v",
                        "libwebp", "-quality", "92", base + ".webp"], { input: frame });
                    if (still.status !== 0) throw still.error || new Error(still.stderr.toString());
                }
                for (let tick = 0; tick < row.hold; ++tick) {
                    if (writeError) throw writeError;
                    if (!movie.stdin.write(frame)) await once(movie.stdin, "drain");
                    ++frames;
                }
            }
        } finally {
            movie.stdin.end();
        }
        const [code] = await closed;
        if (writeError || code !== 0) throw writeError || new Error(`ffmpeg exited with ${code}`);
        console.log(`${id} · ${clip.length} drawings · ${frames} frames · ${fpsNum}/${fpsDen} fps`);
    } finally {
        clip.close();
    }
}
