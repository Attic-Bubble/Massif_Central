// WGSL sources are plain .wgsl files imported as strings and concatenated.
// `#include name` lines (at line start) are replaced by the named chunk, each chunk at most once.

const files = import.meta.glob('./*.wgsl', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

const chunks: Record<string, string> = {};
for (const [path, src] of Object.entries(files)) {
  const name = path.replace('./', '').replace('.wgsl', '');
  chunks[name] = src;
}

/** Resolve a shader by name with its includes and optional `const` defines prepended. */
export function wgsl(name: string, defines: Record<string, number | boolean> = {}): string {
  const seen = new Set<string>();
  const expand = (n: string): string => {
    if (seen.has(n)) return '';
    seen.add(n);
    const src = chunks[n];
    if (src === undefined) throw new Error(`WGSL chunk not found: ${n}`);
    return src.replace(/^#include\s+(\w+)\s*$/gm, (_m, inc: string) => expand(inc));
  };
  let head = '';
  for (const [k, v] of Object.entries(defines)) {
    if (typeof v === 'boolean') head += `const ${k}: bool = ${v};\n`;
    else if (Number.isInteger(v) && !k.startsWith('F_')) head += `const ${k}: i32 = ${v};\n`;
    else head += `const ${k}: f32 = ${Number(v).toFixed(6)};\n`;
  }
  return head + expand(name);
}
