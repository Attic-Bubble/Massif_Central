// WebGPU device bootstrap and small resource helpers.

export const BU = GPUBufferUsage;
export const TU = GPUTextureUsage;
export const SS = GPUShaderStage;

export const HDR_FORMAT: GPUTextureFormat = 'rgba16float';
export const DEPTH_FORMAT: GPUTextureFormat = 'depth32float';

export class Gpu {
  readonly device: GPUDevice;
  readonly queue: GPUQueue;
  readonly context: GPUCanvasContext;
  readonly canvasFormat: GPUTextureFormat;
  readonly hasTimestamps: boolean;
  readonly adapterInfo: string;
  /** shader compile problems collected for the debug panel */
  readonly shaderErrors: string[] = [];
  lost = false;

  private constructor(device: GPUDevice, context: GPUCanvasContext, format: GPUTextureFormat, ts: boolean, info: string) {
    this.device = device;
    this.queue = device.queue;
    this.context = context;
    this.canvasFormat = format;
    this.hasTimestamps = ts;
    this.adapterInfo = info;
  }

  static async create(canvas: HTMLCanvasElement): Promise<Gpu> {
    if (!('gpu' in navigator) || !navigator.gpu) {
      throw new Error('This browser does not expose WebGPU (navigator.gpu is missing).\nUse a current Chrome, Edge or another WebGPU-enabled desktop browser.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter is available on this system.');
    const want: GPUFeatureName[] = [];
    const ts = adapter.features.has('timestamp-query');
    if (ts) want.push('timestamp-query');
    const lim = adapter.limits;
    const device = await adapter.requestDevice({
      requiredFeatures: want,
      requiredLimits: {
        maxBufferSize: Math.min(lim.maxBufferSize, 1024 * 1024 * 1024),
        maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
        maxTextureDimension2D: Math.min(lim.maxTextureDimension2D, 8192),
        maxTextureArrayLayers: Math.min(lim.maxTextureArrayLayers, 256),
        maxStorageBuffersPerShaderStage: Math.min(lim.maxStorageBuffersPerShaderStage, 10),
        maxSampledTexturesPerShaderStage: Math.min(lim.maxSampledTexturesPerShaderStage, 16),
        maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
        maxBindGroups: Math.min(lim.maxBindGroups, 4),
      },
    });
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('Could not create a WebGPU canvas context.');
    const format = navigator.gpu.getPreferredCanvasFormat();
    const info = adapter.info ? `${adapter.info.vendor || '?'} ${adapter.info.architecture || ''} ${adapter.info.description || ''}`.trim() : 'unknown adapter';
    const gpu = new Gpu(device, context, format, ts, info);
    device.addEventListener('uncapturederror', (e) => {
      const msg = (e as GPUUncapturedErrorEvent).error.message;
      console.error('[WebGPU] ' + msg);
      if (gpu.shaderErrors.length < 20) gpu.shaderErrors.push(msg);
    });
    device.lost.then((info) => {
      gpu.lost = true;
      console.error('[WebGPU] device lost: ' + info.reason + ' ' + info.message);
      const el = document.getElementById('error');
      if (el && info.reason !== 'destroyed') {
        el.hidden = false;
        el.innerHTML = '<div>The graphics device was lost (' + info.message + ').\nReload the page — consider a lower quality preset.</div>';
      }
    });
    return gpu;
  }

  buffer(size: number, usage: number, label?: string, mapped = false): GPUBuffer {
    return this.device.createBuffer({ size: Math.max(16, (size + 15) & ~15), usage, label, mappedAtCreation: mapped });
  }

  bufferFrom(data: ArrayBufferView, usage: number, label?: string): GPUBuffer {
    const b = this.buffer(data.byteLength, usage | BU.COPY_DST, label);
    this.queue.writeBuffer(b, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
    return b;
  }

  texture(desc: GPUTextureDescriptor): GPUTexture {
    return this.device.createTexture(desc);
  }

  shader(code: string, label: string): GPUShaderModule {
    const m = this.device.createShaderModule({ code, label });
    m.getCompilationInfo().then((info) => {
      for (const msg of info.messages) {
        if (msg.type === 'info') continue;
        const lines = code.split('\n');
        const ctx = lines.slice(Math.max(0, msg.lineNum - 3), msg.lineNum + 1).join('\n');
        const text = `[WGSL ${msg.type}] ${label}:${msg.lineNum}:${msg.linePos} ${msg.message}\n${ctx}`;
        if (msg.type === 'error') { console.error(text); this.shaderErrors.push(`${label}:${msg.lineNum} ${msg.message}`); }
        else console.warn(text);
      }
    });
    return m;
  }

  /** Read back a GPU buffer (copies through a staging buffer). */
  async readBuffer(src: GPUBuffer, size: number, offset = 0): Promise<ArrayBuffer> {
    const staging = this.device.createBuffer({ size, usage: BU.MAP_READ | BU.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, offset, staging, 0, size);
    this.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return out;
  }
}

/** Writes typed values into an ArrayBuffer by byte offset; used for uniform blocks. */
export class UniformWriter {
  readonly data: ArrayBuffer;
  readonly f: Float32Array;
  readonly u: Uint32Array;
  readonly i: Int32Array;
  constructor(bytes: number) {
    this.data = new ArrayBuffer(bytes);
    this.f = new Float32Array(this.data);
    this.u = new Uint32Array(this.data);
    this.i = new Int32Array(this.data);
  }
  vec4(off: number, x: number, y: number, z: number, w: number) {
    const o = off >> 2;
    this.f[o] = x; this.f[o + 1] = y; this.f[o + 2] = z; this.f[o + 3] = w;
  }
  mat4(off: number, m: Float32Array) {
    this.f.set(m, off >> 2);
  }
}
