// Browser-side parity test: compares browser preprocessing + TF.js model with the
// Python reference values written by the Colab conversion notebook.
import { extractHandROI } from "./preprocess.js";
import { initBackend, loadSibiModel } from "./model.js";

const $ = (id) => document.getElementById(id);
const fmt = (p, classes) => {
  let b = 0;
  for (let i = 1; i < p.length; i++) if (p[i] > p[b]) b = i;
  return { label: classes[b], conf: p[b], text: `${classes[b]} (${(p[b] * 100).toFixed(2)}%)` };
};

async function decodeImage(b64png) {
  const img = new Image();
  img.src = `data:image/png;base64,${b64png}`;
  await img.decode();
  const c = document.createElement("canvas");
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  return { data: ctx.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
}
const rgbOf = (rgba) => {
  const out = new Uint8Array((rgba.length / 4) * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { out[j] = rgba[i]; out[j + 1] = rgba[i + 1]; out[j + 2] = rgba[i + 2]; }
  return out;
};

async function main() {
  try {
    const [config, classes, cases] = await Promise.all(
      ["assets/model_config.json", "assets/classes_letters.json", "assets/parity_cases.json"].map(async (p) => {
        const r = await fetch(p);
        if (!r.ok) throw new Error(`Cannot load ${p} (${r.status})`);
        return r.json();
      }));
    if (JSON.stringify(cases.classes) !== JSON.stringify(classes)) {
      throw new Error("Class order in parity_cases.json differs from assets/classes_letters.json");
    }
    const backend = await initBackend();
    const net = await loadSibiModel("model/model.json", Number(config.img_size), classes.length);
    $("backendInfo").textContent = `TF.js ${tf.version.tfjs} · backend ${backend} · ${net.format}` +
      (net.rescale ? ` · rescale ${net.rescale}` : "");

    let passed = 0;
    for (const c of cases.cases) {
      const img = await decodeImage(c.image_png);
      const hands = c.landmarks.map((h) => h.map(([x, y]) => ({ x, y })));
      const res = extractHandROI(img.data, img.w, img.h, hands, config);
      const pyRoi = rgbOf((await decodeImage(c.py_roi_png)).data);
      let roiDiff = 0;
      for (let i = 0; i < pyRoi.length; i++) roiDiff = Math.max(roiDiff, Math.abs(pyRoi[i] - res.roi[i]));
      const boxOk = JSON.stringify(res.box) === JSON.stringify(c.py_box);

      const pPy = c.py_probs;
      const pOnPy = await net.predict(pyRoi);
      const pOnJs = await net.predict(res.roi);
      let dModel = 0;
      for (let i = 0; i < pPy.length; i++) dModel = Math.max(dModel, Math.abs(pPy[i] - pOnPy[i]));
      const a = fmt(pPy, classes), b = fmt(pOnPy, classes), d = fmt(pOnJs, classes);
      const ok = boxOk && roiDiff <= 2 && a.label === b.label && a.label === d.label && dModel <= 1e-3;
      if (ok) passed++;
      $("rows").insertAdjacentHTML("beforeend", `<tr>
        <td>${c.name}</td><td class="${boxOk ? "pass" : "fail"}">${boxOk ? "same" : `${res.box} vs ${c.py_box}`}</td>
        <td>${roiDiff}</td><td>${a.text}</td><td>${b.text}</td><td>${d.text}</td>
        <td>${dModel.toExponential(2)}</td><td class="${ok ? "pass" : "fail"}">${ok ? "PASS" : "CHECK"}</td></tr>`);
    }
    const all = passed === cases.cases.length;
    $("summary").textContent = `Results: ${passed}/${cases.cases.length} cases passed`;
    $("loadState").textContent = all ? "All passed" : "Some cases need checking";
    $("loadState").className = `pill ${all ? "pill-ok" : "pill-error"}`;
  } catch (err) {
    console.error(err);
    $("loadState").textContent = "Failed"; $("loadState").className = "pill pill-error";
    $("message").textContent = err.message; $("message").className = "message error";
  }
}
main();
