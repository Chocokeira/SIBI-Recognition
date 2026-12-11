// Load the converted CNN with TensorFlow.js (global `tf` from the <script> tag).
// Supports both converter outputs: "layers-model" (tf.loadLayersModel) and
// "graph-model" (tf.loadGraphModel). The model expects raw RGB 0..255 because the
// Keras model contains Rescaling(1/255). A model written by the manual fallback in
// the Colab notebook has no Rescaling layer and declares `sibiPreprocess.rescale`
// in model.json, which is applied here instead.

export async function initBackend() {
  for (const backend of ["webgl", "cpu"]) {
    try {
      if (await tf.setBackend(backend)) {
        await tf.ready();
        return tf.getBackend();
      }
    } catch (err) {
      console.warn(`TF.js backend ${backend} unavailable`, err);
    }
  }
  throw new Error("No TensorFlow.js backend available");
}

export async function loadSibiModel(modelUrl, expectedSize, expectedClasses) {
  const url = new URL(modelUrl, document.baseURI).href;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Model file not found (${resp.status}): ${modelUrl}`);
  const json = await resp.json();
  const format = json.format === "graph-model" ? "graph-model" : "layers-model";
  const rescale = json.sibiPreprocess && json.sibiPreprocess.rescale ? Number(json.sibiPreprocess.rescale) : null;
  const model = format === "graph-model" ? await tf.loadGraphModel(url) : await tf.loadLayersModel(url);

  const inShape = model.inputs[0].shape;          // e.g. [-1|null, 128, 128, 3]
  if (inShape[1] !== expectedSize || inShape[2] !== expectedSize || inShape[3] !== 3) {
    throw new Error(`Input shape mismatch: model ${JSON.stringify(inShape)}, config ${expectedSize}x${expectedSize}x3`);
  }

  function run(rgbUint8) {
    return tf.tidy(() => {
      let x = tf.tensor4d(Float32Array.from(rgbUint8), [1, expectedSize, expectedSize, 3], "float32");
      if (rescale) x = x.mul(rescale);
      let y = model.predict(x);
      if (Array.isArray(y)) y = y[0];
      else if (!(y instanceof tf.Tensor)) y = Object.values(y)[0];   // named outputs
      return y.reshape([-1]);
    });
  }

  async function predict(rgbUint8) {
    const y = run(rgbUint8);
    try {
      return await y.data();                     // Float32Array, length = classes
    } finally {
      y.dispose();
    }
  }

  // warm-up (compiles WebGL shaders) + output size check
  const probs = await predict(new Uint8Array(expectedSize * expectedSize * 3));
  if (probs.length !== expectedClasses) {
    throw new Error(`Class mapping mismatch: model has ${probs.length} outputs, classes file has ${expectedClasses}`);
  }
  return { model, format, rescale, predict };
}
