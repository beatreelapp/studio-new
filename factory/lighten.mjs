// Makes a 3D guest light enough for a phone: at most about 10,000 triangles and one 1024 px WebP picture per texture.
// node factory/lighten.mjs in.glb out.glb [maxTriangles] [all|geo|tex] [textureSize]   (geo: only fewer triangles; tex: only lighter pictures)
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { dedup, prune, weld, simplify, textureCompress } from '@gltf-transform/functions';
import { MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';

const [inp, out, maxArg, mode = 'all', texArg] = process.argv.slice(2), maxTris = +maxArg || 10000, tex = +texArg || 1024;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
const doc = await io.read(inp);
const count = () => { let t = 0; for (const m of doc.getRoot().listMeshes()) for (const p of m.listPrimitives()) { const i = p.getIndices(); t += (i ? i.getCount() : p.getAttribute('POSITION').getCount()) / 3; } return Math.round(t); };
const before = count();
await MeshoptSimplifier.ready;
const steps = [dedup(), weld()];
if (mode !== 'tex' && before > maxTris) steps.push(simplify({ simplifier: MeshoptSimplifier, ratio: maxTris / before, error: 0.05 }));
steps.push(prune());
if (mode !== 'geo') steps.push(textureCompress({ encoder: sharp, targetFormat: 'webp', resize: [tex, tex] }));
await doc.transform(...steps);
await io.write(out, doc);
console.log(`lightened ${inp}: ${before} -> ${count()} triangles`);
