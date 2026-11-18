#!/usr/bin/env python3
"""Dev harness: open the app in Chrome (SwiftShader WebGPU under Xvfb), run JS steps, take screenshots.

usage: xvfb-run -a -s "-screen 0 1600x1000x24" python3 tools/shot.py URL OUT.png [--w 1280 --h 720]
       [--js "code"]... [--wait-ready 300] [--frames N] [--shots spec.json]
"""
import argparse, asyncio, json, sys, time
from playwright.async_api import async_playwright

FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-vulkan=swiftshader",
         "--use-webgpu-adapter=swiftshader", "--no-sandbox", "--disable-gpu-sandbox",
         "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
         "--disable-backgrounding-occluded-windows", "--enable-logging", "--log-file=/tmp/chrome.log", "--v=0"]

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("out")
    ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--js", action="append", default=[])
    ap.add_argument("--wait-ready", type=float, default=600)
    ap.add_argument("--shots", default=None, help="json list of {name, js, wait}")
    ap.add_argument("--sleep", type=float, default=0)
    a = ap.parse_args()
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=False, args=FLAGS)
        pg = await b.new_page(viewport={"width": a.w, "height": a.h})
        logs = []
        def onlog(m):
            t = m.text
            logs.append(t)
            if len(t) > 1500: t = t[:1500] + "…"
            print("[console]", t, flush=True)
        pg.on("console", onlog)
        gpu_errors = []
        pg.on("pageerror", lambda e: print("[pageerror]", e, flush=True))
        t0 = time.time()
        await pg.goto(a.url)
        try:
            await pg.wait_for_function("window.__massif && (window.__massif.ready === true || window.__massif.error)", timeout=a.wait_ready * 1000, polling=500)
            err = await pg.evaluate("window.__massif.error || null")
            if err:
                print("[harness] app error:", err, flush=True); await pg.screenshot(path=a.out); await b.close(); return
        except Exception as e:
            print("[harness] not ready:", e, flush=True)
        print(f"[harness] ready after {time.time()-t0:.1f}s", flush=True)
        for js in a.js:
            r = await pg.evaluate(js)
            if r is not None: print("[js]", r, flush=True)
        if a.sleep: await asyncio.sleep(a.sleep)
        if a.shots:
            shots = json.load(open(a.shots))
            for s in shots:
                t1 = time.time()
                if s.get("js"):
                    r = await pg.evaluate(s["js"])
                    if r is not None: print("[js]", r, flush=True)
                if s.get("frames"):
                    await pg.evaluate(f"window.__massif.waitFrames({s['frames']})")
                    print(f"[harness] frames done {time.time()-t1:.1f}s", flush=True)
                if s.get("wait"): await asyncio.sleep(s["wait"])
                await pg.screenshot(path=s["name"], timeout=600000)
                print(f"[harness] shot {s['name']} {time.time()-t1:.1f}s", flush=True)
        else:
            await pg.screenshot(path=a.out)
        await b.close()

asyncio.run(main())
