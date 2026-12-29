// The page in a real (headless) Chrome against scripts/demo.py: drawn faces, invented names, no Frigate. No packages needed.
//   node tests/ui_check.mjs [folder for the README screenshots]
// PYTHON = python command (default python3), CHROME = path to Chrome or Chromium.
import fs from "node:fs"; import os from "node:os"; import path from "node:path"; import { spawn } from "node:child_process";

const out = process.argv[2], port = 18975, base = `http://127.0.0.1:${port}`;
const chrome = process.env.CHROME ?? { win32: "C:/Program Files/Google/Chrome/Application/chrome.exe", darwin: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" }[process.platform] ?? "google-chrome";
const demo = spawn(process.env.PYTHON ?? "python3", ["-m", "scripts.demo", String(port)], { stdio: ["ignore", "ignore", "inherit"] });
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bfr-ui-"));
const browser = spawn(chrome, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${dir}`, "--no-first-run", "about:blank"]);
let n = 0, bad = 0;
const waiting = new Map(), errors = [], sleep = (ms) => new Promise((r) => setTimeout(r, ms));
try {
  for (let i = 0; ; i++) { try { if ((await fetch(`${base}/api/healthz`)).ok) break; } catch {} if (i > 120) throw new Error("the demo did not start"); await sleep(250); }
  const ws = new WebSocket(await new Promise((r) => { let t = ""; browser.stderr.on("data", (d) => { t += d; const m = t.match(/ws:\/\/\S+/); if (m) r(m[0]); }); }));
  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id) waiting.get(d.id)?.(d); else if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description ?? "error"); };
  const raw = (method, params = {}, sessionId) => new Promise((r) => { const id = ++n; waiting.set(id, r); ws.send(JSON.stringify({ id, method, params, sessionId })); });
  const { result: { targetId } } = await raw("Target.createTarget", { url: "about:blank" });
  const { result: { sessionId: s } } = await raw("Target.attachToTarget", { targetId, flatten: true });
  const js = async (code) => {
    const x = (await raw("Runtime.evaluate", { expression: `(async()=>{const wait=(ms)=>new Promise(r=>setTimeout(r,ms));const until=async(f)=>{for(let i=0;i<80;i++){if(f())return true;await wait(100)}return false};${code}})()`, awaitPromise: true, returnByValue: true }, s)).result;
    if (x.exceptionDetails) errors.push(`test: ${x.exceptionDetails.exception?.description}`);
    return x.result?.value;
  };
  const check = (name, got, want) => { const ok = JSON.stringify(got) === JSON.stringify(want); bad += !ok; console.log(ok ? "ok  " : "FAIL", name, ok ? "" : `got ${JSON.stringify(got)} want ${JSON.stringify(want)}`); };
  const size = (width, height, scale = 1) => raw("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: width < 600 }, s);
  const shot = async (name) => { if (!out) return; await js(`scrollTo(0,0);$("#toast").className="toast"`); await sleep(500); fs.writeFileSync(path.join(out, `${name}.png`), Buffer.from((await raw("Page.captureScreenshot", { format: "png" }, s)).result.data, "base64")); };
  const counts = async () => (await (await fetch(`${base}/api/state`)).json()).counts;
  const cards = `$$("#review-grid .card:not(.leaving)")`, answered = `$$(".leaving").length===0&&$("#toast").classList.contains("show")`;

  await raw("Runtime.enable", {}, s); await raw("Page.enable", {}, s); await size(1280, 860, out ? 2 : 1);
  await raw("Page.navigate", { url: base }, s); await sleep(500);
  await js(`return until(()=>${cards}.length>0)`);
  check("by person first, one card per person", await js(`return [${cards}.length,$("#ways [aria-pressed=true]").textContent,$(".person-card .assign").textContent]`), [6, "By person", "Assign all 64"]);
  check("a known person is suggested, a stranger is not", await js(`return [${cards}[0].querySelector("input").value,${cards}[3].querySelector("input").value]`), ["Alex", ""]);
  await shot("review");

  await js(`${cards}[0].querySelector(".assign").click();return until(()=>${answered}&&${cards}.length===5)`);
  check("one click names all, Frigate learns a few", await js(`return /^Labelled Alex, 64 crops · taught Frigate \\d+Undo$/.test($("#toast").textContent)`), true);
  check("counted", [(await counts()).labeled, (await counts()).review], [12 + 64, 90]);
  await js(`$("#toast .undo").click();return until(()=>${answered}&&${cards}.length===6)`);
  check("undo", [(await counts()).labeled, (await counts()).review, await js(`return $("#toast").textContent`)], [12, 154, "Back to review"]);

  await js(`${cards}[3].querySelector(".assign").click();await wait(200)`);
  check("no name: nothing happens, the field gets the cursor", [(await counts()).labeled, await js(`return document.activeElement===${cards}[3].querySelector("input")`)], [12, true]);
  await js(`const i=document.activeElement;i.value="Maria";i.dispatchEvent(new Event("input"));i.dispatchEvent(new KeyboardEvent("keydown",{key:"Enter"}));await wait(200)`);
  check("picking a name does not save yet", (await counts()).labeled, 12);
  await js(`${cards}[3].querySelector(".assign").click();return until(()=>${answered}&&${cards}.length===5)`);
  check("a new person", [(await counts()).labeled, (await (await fetch(`${base}/api/people`)).json()).map((p) => p.name)], [24, ["Alex", "Maria", "Riley", "Sam"]]);

  await js(`${cards}[1].querySelector(".neutral").click();await wait(400)`);
  check("look through: least alike first", await js(`const a=$$("#review-detail .pick .tag").map(t=>parseInt(t.textContent));return [a.length,a.every((x,i)=>!i||x>=a[i-1]),$$(".picks button").every(b=>b.disabled)]`), [41, true, true]);
  await js(`$$("#review-detail .pick")[0].click();$$("#review-detail .pick")[1].click();await wait(50)`);
  await shot("look-through");
  await js(`$("[data-do=out]").click();await wait(200)`);
  check("two taken out, only here", [await js(`return $("#review-detail .assign").textContent`), (await counts()).review], ["Assign all 39", 142]);
  await js(`$$("#review-detail .pick")[0].click();$("[data-do=reject]").click();return until(()=>$("#review-detail .assign").textContent==="Assign all 38")`);
  check("not a face", (await counts()).rejected, 1);
  await js(`$("#review-detail .assign").click();return until(()=>${cards}.length>0&&!$("#review-detail").childElementCount)`);
  const c1 = await counts();  // look-alikes of the "not a face" crop are filtered by themselves
  check("the rest is named, nothing is lost", [c1.labeled, c1.review + c1.auto_rejected], [24 + 38, 142 - 1 - 38 + 9]);

  await js(`$("[data-way=visits]").click();return until(()=>$$("#review-grid .more").length>0)`);
  check("by visit: several crops of one event are one card", await js(`return [$$(".person-card").length,/^\\+\\d$/.test($(".more").textContent)]`), [0, true]);
  await shot("review-by-visit");
  const before = (await counts()).review;
  const k = await js(`const c=$(".more").closest(".card"),k=1+parseInt($(".more",c).textContent);$(".more",c).click();await wait(100);const seen=$$(".rest .thumb",c).length;c.focus();c.dispatchEvent(new KeyboardEvent("keydown",{key:"x"}));await wait(900);return [k,seen]`);
  check("key x: the whole visit is no face", [k[1], before - (await counts()).review >= k[0]], [k[0] - 1, true]);
  await js(`$("[data-tab=people]").click();await wait(300);$("[data-tab=review]").click();await wait(500)`);
  check("the choice stays", await js(`return $("#ways [aria-pressed=true]").textContent`), "By visit");

  await js(`$("[data-way=people]").click();return until(()=>$$(".person-card").length>0)`);
  await size(390, 844, out ? 2 : 1); await sleep(300);
  check("phone: nothing wider than the screen", await js(`return document.documentElement.scrollWidth<=390&&${cards}.every(c=>c.getBoundingClientRect().right<=390)`), true);
  await shot("phone");
  await size(1280, 860, out ? 2 : 1);
  for (const [tab, sel] of [["people", "#people-list .person-row"], ["filtered", "#filtered-grid .card"], ["settings", ".settings"]]) {
    await js(`$("[data-tab=${tab}]").click();return until(()=>$("${sel}"))`);
    check(`${tab} opens`, await js(`return $$("${sel}").length>0`), true); await shot(tab);
  }
  check("no errors on the page", errors, []);
} catch (e) { bad++; console.log("FAIL", e); } finally { demo.kill(); browser.kill(); }
console.log(bad ? `${bad} FAILED` : "ALL OK");
process.exit(bad ? 1 : 0);
