// Local model selection. Only read the named assets at the top level.
// LFS sizes and SHA-256 from sayakaaiart/gnm-v4-lite revision
// 5c626890145ff9773ec131a3516e336d206893e8. No weights are bundled or fetched.
const assets = new Map([
    ["params.onnx", [1867024, "1dca10306ceaa735d35021d4daf83c489de61b807ad4241f382cd03228ae3974"]],
    ["landmarks.onnx", [33320555, "cd429a8016e008242ea60a820e5a95250849c52b07549750023b8be096c42e2e"]],
    ["landmarks_fp16.onnx", [17140706, "452d1c9dfd65ab9df6f4da28cd720be815578648e1d6a02b74b89388b335227e"]],
    ["face_detector.onnx", [232589, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"]],
    ["geometry.npz", [2477974, "8ff5249bfb3dd252c184bc0851b8b6934c52ab73d478a224d3803f51a120e849"]],
]);

function selection(input) {
    const list = input?.name ? [input] : input;
    if (!Number.isInteger(list?.length) || list.length < 1 || list.length > 64) {
        throw new Error("Select the GNM Lite model files");
    }
    const selected = new Map();
    for (const item of list) {
        if (!assets.has(item.name)) continue;
        if (selected.has(item.name)) throw new Error(`Duplicate ${item.name}`);
        selected.set(item.name, item);
    }
    if (!selected.has("params.onnx")) throw new Error("Select params.onnx");
    return [...selected.values()];
}

function checkFile(file) {
    if (!(file instanceof File) || file.size !== assets.get(file.name)?.[0]) {
        throw new RangeError(`Wrong GNM Lite file size for ${file.name}`);
    }
    return file;
}

// Read only the requested variant. Validate immutable File snapshots before
// passing bytes to the runtime, including on every subsequent visit.
export async function gnmBytes(file) {
    checkFile(file);
    const bytes = new Uint8Array(await file.arrayBuffer());
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const hex = Array.from(new Uint8Array(digest), x => x.toString(16).padStart(2, "0")).join("");
    if (hex !== assets.get(file.name)[1]) throw new Error(`Wrong GNM Lite checksum for ${file.name}`);
    return bytes;
}

async function access(mode, operation) {
    const db = await new Promise((resolve, reject) => {
        const req = indexedDB.open("SplatReel-gnm-v4-lite", 1);
        req.onupgradeneeded = () => req.result.createObjectStore("local");
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
    });
    try {
        return await new Promise((resolve, reject) => {
            const tx = db.transaction("local", mode);
            tx.onabort = () => reject(tx.error);
            const request = operation(tx.objectStore("local"));
            tx.oncomplete = () => resolve(request.result);
        });
    } finally {
        db.close();
    }
}

// Also accepts an existing directory handle or file handles from a drop.
// Store only the selected file handles, never a directory or weight bytes.
export async function selectGnm(source, { remember = false } = {}) {
    if (source?.kind === "directory") {
        const handles = [];
        for (const name of assets.keys()) {
            try {
                handles.push(await source.getFileHandle(name));
            } catch (error) {
                if (error.name !== "NotFoundError") throw error;
            }
        }
        source = handles;
    }
    const selected = selection(source);
    const files = await Promise.all(selected.map(async f => checkFile(f.kind === "file" ? await f.getFile() : f)));
    if (remember) {
        if (!globalThis.FileSystemFileHandle || selected.some(f => !(f instanceof FileSystemFileHandle))) {
            throw new Error("Remembering a model requires file handles from the system picker");
        }
        await access("readwrite", store => store.put(selected, "handles"));
    }
    return files;
}

// Invoke directly from a user gesture. An ordinary <input multiple> can
// supply its FileList to openGnm when these optional pickers are unavailable.
export async function pickGnm({ directory = true, remember = false } = {}) {
    if (!(directory ? globalThis.showDirectoryPicker : globalThis.showOpenFilePicker)) {
        throw new DOMException("Use a regular multi-file input for GNM Lite", "NotSupportedError");
    }
    const handles = directory
        ? await globalThis.showDirectoryPicker({ mode: "read" })
        : await globalThis.showOpenFilePicker({
            multiple: true,
            types: [{ description: "GNM Lite models", accept: { "application/octet-stream": [".onnx", ".npz"] } }],
        });
    return selectGnm(handles, { remember });
}

export async function restoreGnm() {
    try {
        const handles = await access("readonly", store => store.get("handles"));
        if (!handles) return { status: "none" };
        for (const handle of handles) {
            if (await handle.queryPermission({ mode: "read" }) !== "granted") return { status: "permission" };
        }
        return { status: "ready", files: await selectGnm(handles) };
    } catch (error) {
        if (error.name === "NotAllowedError") return { status: "permission" };
        if (["NotFoundError", "NotReadableError", "RangeError"].includes(error.name)) return { status: "missing" };
        return { status: "unavailable" };
    }
}

export async function forgetGnm() {
    await access("readwrite", store => store.delete("handles"));
}
